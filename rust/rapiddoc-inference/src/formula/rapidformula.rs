//! Native FormulaNet RapidFormula-M inference. No interpreter or external graph files.
use crate::{error, onnx::rapidformula::Weights, provider, Device, Model};
use ort::{
    AsPointer,
    environment::Environment,
    memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType},
    session::{Session, IoBinding},
    value::{Tensor, PrimitiveTensorElementType},
};
use rapiddoc_core::{Error, ErrorCode};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

mod rapidformula_cuda;
fn fail(e: impl std::fmt::Display) -> Error {
    error(
        ErrorCode::RuntimeUnavailable,
        format!("RapidFormula-M: {e}"),
    )
}

/// Number of parallel decoder slots requested for RapidFormula-M CUDA.
pub fn cuda_batch_width() -> Result<usize, Error> {
    parse_cuda_width(std::env::var("RAPIDDOC_FORMULA_CUDA_BATCH").ok().as_deref())
}

fn parse_cuda_width(value: Option<&str>) -> Result<usize, Error> {
    match value.unwrap_or("8") {
        n @ ("1" | "2" | "4" | "8" | "16" | "32") => Ok(n.parse().unwrap()),
        _ => Err(fail("RAPIDDOC_FORMULA_CUDA_BATCH must be 1, 2, 4, 8, 16 or 32")),
    }
}

#[test]
fn cuda_batch_width_options() {
    assert_eq!(parse_cuda_width(None).unwrap(), 8);
    for n in [1, 2, 4, 8, 16, 32] {
        assert_eq!(parse_cuda_width(Some(&n.to_string())).unwrap(), n);
    }
    for n in ["0", "3", "64", ""] {
        assert!(parse_cuda_width(Some(n)).is_err());
    }
}

struct Factory {
    env: Environment,
    runtime: PathBuf,
    device: Device,
    threads: usize,
}
impl Factory {
    fn session(&self, bytes: &[u8], capture: bool) -> Result<Session, Error> {
        let b = Session::builder(&self.env)
            .map_err(fail)?
            .with_intra_threads(self.threads.max(1))
            .map_err(fail)?
            .with_config_entry("session.intra_op.allow_spinning", "0")
            .map_err(fail)?;
        let mut b = match self.device {
            #[cfg(feature = "cuda")]
            Device::Cuda => b
                .with_execution_providers([ort::ep::CUDA::default()
                    .with_tf32(false)
                    .with_conv_algorithm_search(ort::ep::cuda::ConvAlgorithmSearch::Heuristic)
                    .with_cuda_graph(capture)
                    .build()
                    .error_on_failure()])
                .map_err(fail)?,
            Device::WebGPU => {
                provider::configure_capture(b, &self.env, &self.runtime, self.device, capture)?
            }
            Device::Cpu => b,
            _ => return Err(fail("select CPU, CUDA or WebGPU")),
        };
        b.commit_from_memory(bytes).map_err(fail)
    }
}

pub(crate) enum Native {
    Cpu(Session),
    Gpu(Box<std::sync::Mutex<Gpu>>),
}
impl Native {
    pub(crate) fn open(
        model: &crate::onnx::rapidformula::V1,
        device: Device,
        env: &Environment,
        runtime: &Path,
        threads: usize,
        operators: &[PathBuf],
    ) -> Result<(Session, Self), Error> {
        let (enc, w) = model.split(device == Device::Cpu)?;
        // A zero thread count means automatic. The recurrent CPU session used
        // max(1) below, turning that default into a single thread on every host.
        let threads = if device == Device::Cpu && threads == 0 {
            std::thread::available_parallelism().map_or(1, |n| (n.get() / 4).clamp(1, 4))
        } else {
            threads
        };
        let f = Factory {
            device,
            env: env.clone(),
            runtime: runtime.into(),
            threads,
        };
        let session = f.session(&enc, false)?;
        drop(enc);
        let native = if device == Device::Cpu {
            Self::Cpu(f.session(&w.graph(1, false)?, false)?)
        } else {
            let mut tokens = w.floats("step_decoder_model_decoder_embed_tokens_weight_half")?;
            for v in &mut tokens {
                *v *= 512_f32.sqrt();
            }
            Self::Gpu(Box::new(std::sync::Mutex::new(Gpu {
                cross: f.session(&w.graph(0, false)?, false)?,
                table: w.ints("table")?,
                draft: w.ints("draft_local")?,
                positions: w.floats("step_decoder_model_decoder_embed_positions_weight_half")?,
                replay: if device == Device::Cuda {
                    rapidformula_cuda::Replay::open(&w, runtime, operators)?
                } else {
                    None
                },
                tokens,
                blocks: BTreeMap::new(),
                w,
                f,
            })))
        };
        Ok((session, native))
    }
    fn predict(&mut self, encoder: &mut Session, values: Vec<f32>) -> Result<Vec<i64>, Error> {
        let x = Tensor::from_array(([1, 1, 384, 384], values)).map_err(fail)?;
        let outputs = encoder.run(ort::inputs![x]).map_err(fail)?;
        match self {
            Self::Cpu(dec) => {
                let y = dec.run(ort::inputs![&outputs[0]]).map_err(fail)?;
                Ok(y[0].try_extract_tensor::<i64>().map_err(fail)?.1.to_vec())
            }
            Self::Gpu(g) => g
                .get_mut()
                .map_err(fail)?
                .decode(outputs[0].try_extract_tensor::<f32>().map_err(fail)?.1),
        }
    }
}

impl Model {
    pub(super) fn cuda_batch_enabled(&mut self) -> Result<bool, Error> {
        let Some(Native::Gpu(g)) = self.rapidformula.as_mut() else {
            return Ok(false);
        };
        Ok(g.get_mut()
            .map_err(fail)?
            .replay
            .as_ref()
            .is_some_and(|r| r.supports_batch()))
    }

    pub(super) fn rapidformula_batch(&mut self, values: &[f32]) -> Result<Vec<Vec<i64>>, Error> {
        let Some(native @ Native::Gpu(_)) = self.rapidformula.as_mut() else {
            return Err(fail("expected RapidFormula GPU"));
        };
        let Native::Gpu(g) = native else {
            unreachable!()
        };
        let gpu = g.get_mut().map_err(fail)?;
        let mut cross = Vec::new();
        for crop in values.chunks_exact(384 * 384) {
            let x = Tensor::from_array(([1, 1, 384, 384], crop.to_vec())).map_err(fail)?;
            let encoded = self.session.run(ort::inputs![x]).map_err(fail)?;
            let features = encoded[0].try_extract_tensor::<f32>().map_err(fail)?.1;
            let x = Tensor::from_array(([144, 2048], features.to_vec())).map_err(fail)?;
            let projected = gpu.cross.run(ort::inputs![x]).map_err(fail)?;
            let mut row = Vec::with_capacity(12 * 144 * 512);
            for i in 0..12 {
                row.extend_from_slice(projected[i].try_extract_tensor::<f32>().map_err(fail)?.1);
            }
            cross.push(row);
        }
        let mut rows = gpu
            .replay
            .as_mut()
            .ok_or_else(|| fail("missing CUDA plugin"))?
            .decode_batch(&cross, &gpu.tokens, &gpu.positions, &gpu.draft, &gpu.table)?;
        drop(cross);
        for (row, crop) in rows.iter_mut().zip(values.chunks_exact(384 * 384)) {
            if row.last() != Some(&2) {
                *row = native.predict(&mut self.session, inset(crop))?;
            }
        }
        Ok(rows)
    }

    // Only invoked after both normal decoding and the inset retry lack EOS.
    // Never retry recursively or accept a partial sequence.
    pub(super) fn recover_rapidformula(
        &mut self,
        rgb: &rapiddoc_core::pillow_resize::Rgb,
    ) -> Result<Option<Vec<i64>>, Error> {
        use rapiddoc_core::pillow_resize::Rgb;
        let (w, h) = (rgb.w, rgb.h);
        let candidates = if let Some(clean) = super::speckle::clean(rgb) {
            vec![clean]
        } else if w >= 5 * h && h >= 32 && w * h <= 2_000_000 {
            let middle = w.div_ceil(2);
            let ruled = rgb.data.chunks_exact(w * 3).any(|row| {
                let dark = |lo: usize, hi: usize| {
                    row[lo * 3..hi * 3]
                        .chunks_exact(3)
                        .filter(|p| p[0] < 135)
                        .count()
                };
                dark(0, middle) > w / 4 && dark(middle, w) > w / 4
            });
            if ruled
                && rgb.data.chunks_exact(w * 3).all(|row| {
                    row[(middle - 2) * 3..(middle + 2) * 3]
                        .iter()
                        .all(|&v| v >= 135)
                })
            {
                [(0, middle), (middle, w)]
                    .into_iter()
                    .map(|(a, b)| Rgb {
                        w: b - a,
                        h,
                        data: rgb
                            .data
                            .chunks_exact(w * 3)
                            .flat_map(|row| row[a * 3..b * 3].iter().copied())
                            .collect(),
                    })
                    .collect()
            } else {
                let height = (3 * h).div_ceil(2);
                let mut data = Vec::with_capacity(height * w * 3);
                for y in 0..height {
                    let pos = ((y as f64 + 0.5) / 1.5 - 0.5).max(0.);
                    let a = pos as usize;
                    let b = (a + 1).min(h - 1);
                    let t = pos - a as f64;
                    for j in 0..w * 3 {
                        data.push(
                            ((1. - t) * rgb.data[a * w * 3 + j] as f64
                                + t * rgb.data[b * w * 3 + j] as f64)
                                .round() as u8,
                        );
                    }
                }
                vec![Rgb { w, h: height, data }]
            }
        } else {
            return Ok(None);
        };
        let mut result = vec![0];
        for image in candidates {
            let x = crate::formula_preprocess::prepare(&image.data, image.w, image.h, 384, 384)?;
            let ids = self
                .rapidformula
                .as_mut()
                .ok_or_else(|| fail("wrong model"))?
                .predict(&mut self.session, x.values)?;
            if ids.len() < 3 || ids.last() != Some(&2) || result.len() + ids.len() > 2562 {
                return Ok(None);
            }
            result.extend_from_slice(&ids[1..ids.len() - 1]);
        }
        result.push(2);
        Ok(Some(result))
    }

    /// Run one normalized 384 by 384 crop, including a bounded inset retry.
    pub fn rapidformula_tokens(&mut self, x: &[f32]) -> Result<Vec<i64>, Error> {
        if x.len() != 384 * 384 {
            return Err(fail("invalid crop size"));
        }
        let native = self
            .rapidformula
            .as_mut()
            .ok_or_else(|| fail("wrong model"))?;
        let ids = native.predict(&mut self.session, x.to_vec())?;
        if ids.last() == Some(&2) {
            return Ok(ids);
        }
        native.predict(&mut self.session, inset(x))
    }
}

fn inset(x: &[f32]) -> Vec<f32> {
    let mut a = vec![0.; 384 * 384];
    let mut b = a.clone();
    for j in 0usize..384 {
        let p = (j.clamp(8, 375) as f64 - 7.5) * (384. / 368.) - 0.5;
        let lo = p as usize;
        let u = (p - lo as f64) as f32;
        for i in 0..384 {
            a[j * 384 + i] = x[i * 384 + lo] * (1. - u) + x[i * 384 + lo + 1] * u;
        }
    }
    for i in 0usize..384 {
        let p = (i.clamp(8, 375) as f64 - 7.5) * (384. / 368.) - 0.5;
        let lo = p as usize;
        let u = (p - lo as f64) as f32;
        for j in 0..384 {
            b[i * 384 + j] = a[j * 384 + lo] * (1. - u) + a[j * 384 + lo + 1] * u;
        }
    }
    b
}

// Synchronous ORT copies keep captured device addresses stable. No device
// pointer is dereferenced by Rust, and the bound values outlive each run.
fn copy<T: PrimitiveTensorElementType + std::fmt::Debug>(
    env: &Environment,
    src: &Tensor<T>,
    dst: &mut Tensor<T>,
) -> Result<(), Error> {
    if src.dtype() != dst.dtype() {
        return Err(fail("device copy shape mismatch"));
    }
    #[cfg(feature = "cuda")]
    if src.memory_info().allocation_device() == AllocationDevice::CUDA
        || dst.memory_info().allocation_device() == AllocationDevice::CUDA
    {
        static CUDA: std::sync::OnceLock<libloading::Library> = std::sync::OnceLock::new();
        // SAFETY: the CUDA EP already loaded this runtime. The handle stays
        // alive for the lifetime of every invocation. Only device 0 is used.
        unsafe {
            if CUDA.get().is_none() {
                let name = if cfg!(windows) {
                    "cudart64_12.dll"
                } else {
                    "libcudart.so.12"
                };
                let _ = CUDA.set(libloading::Library::new(name).map_err(fail)?);
            }
            let memcpy = CUDA
                .get()
                .unwrap()
                .get::<unsafe extern "system" fn(
                    *mut std::ffi::c_void,
                    *const std::ffi::c_void,
                    usize,
                    i32,
                ) -> i32>(b"cudaMemcpy\0")
                .map_err(fail)?;
            let bytes = src.shape().num_elements() * std::mem::size_of::<T>();
            let rc = memcpy(dst.data_ptr_mut(), src.data_ptr(), bytes, 4);
            if rc != 0 {
                return Err(fail(format!("cudaMemcpy failed {rc}")));
            }
        }
        return Ok(());
    }
    // SAFETY: both OrtValues belong to this environment, have matching type
    // and shape, and live until the synchronous null-stream call returns.
    unsafe {
        ort::Error::result_from_status((ort::api().CopyTensors)(
            env.ptr().cast_mut(),
            &src.ptr(),
            &mut dst.ptr(),
            std::ptr::null_mut(),
            1,
        ))
    }
    .map_err(fail)
}
struct Block {
    io: IoBinding,
    inputs: Vec<Tensor<f32>>,
    shift: Tensor<i32>,
    cache: Tensor<f32>,
    ids: Tensor<i64>,
    draft: Tensor<i64>,
    updated: Tensor<f32>,
    session: Session,
}
impl Block {
    fn new(f: &Factory, w: &Weights, n: usize) -> Result<Self, Error> {
        let session = f.session(&w.graph(n, f.device == Device::Cuda)?, true)?;
        let device = if f.device == Device::Cuda {
            AllocationDevice::CUDA
        } else {
            AllocationDevice::WEBGPU_BUFFER
        };
        let mem =
            MemoryInfo::new(device, 0, AllocatorType::Device, MemoryType::Default).map_err(fail)?;
        let alloc = Allocator::new(&session, mem).map_err(fail)?;
        let mut io = session.create_binding().map_err(fail)?;
        let mut inputs = vec![];
        let cache = Tensor::new(&alloc, [12, 16, n, 32]).map_err(fail)?;
        let shift = Tensor::new(&alloc, [n]).map_err(fail)?;
        io.bind_input("cache", &cache).map_err(fail)?;
        io.bind_input("shift", &shift).map_err(fail)?;
        for k in 0..14 {
            let (name, shape) = match k {
                0 => ("emb".to_owned(), vec![5, 512]),
                1 => ("mask".to_owned(), vec![5, n + 5]),
                _ => (format!("cross{}", k - 2), vec![16, 144, 32]),
            };
            let t = Tensor::new(&alloc, shape).map_err(fail)?;
            io.bind_input(name, &t).map_err(fail)?;
            inputs.push(t);
        }
        let mut ids = Tensor::new(&alloc, [5usize]).map_err(fail)?;
        let mut draft = Tensor::new(&alloc, [5usize, 4]).map_err(fail)?;
        let mut updated = Tensor::new(&alloc, [12, 16, n, 32]).map_err(fail)?;
        io.bind_output(session.outputs()[0].name(), &mut ids)
            .map_err(fail)?;
        io.bind_output(session.outputs()[1].name(), &mut draft)
            .map_err(fail)?;
        io.bind_output(session.outputs()[2].name(), &mut updated)
            .map_err(fail)?;
        Ok(Self {
            io,
            inputs,
            shift,
            cache,
            ids,
            draft,
            updated,
            session,
        })
    }
}
pub(crate) struct Gpu {
    f: Factory,
    w: Weights,
    cross: Session,
    blocks: BTreeMap<usize, Block>,
    replay: Option<rapidformula_cuda::Replay>,
    tokens: Vec<f32>,
    positions: Vec<f32>,
    table: Vec<i64>,
    draft: Vec<i64>,
}
impl Gpu {
    fn decode(&mut self, features: &[f32]) -> Result<Vec<i64>, Error> {
        let env = &self.f.env;
        let x = Tensor::from_array(([144, 2048], features.to_vec())).map_err(fail)?;
        let projected = self.cross.run(ort::inputs![x]).map_err(fail)?;
        let mut cross = Vec::new();
        if self.replay.is_some() {
            for i in 0..12 {
                cross.extend_from_slice(projected[i].try_extract_tensor::<f32>().map_err(fail)?.1);
            }
        }
        let mut hist = vec![0usize];
        let mut ids = [0usize; 5];
        let mut prev = 0;
        let mut result = Tensor::from_array(([5], vec![0i64; 5])).map_err(fail)?;
        let mut draft = Tensor::from_array(([5, 4], vec![0i64; 20])).map_err(fail)?;
        for it in 0..2560 {
            let off = hist.len() - 1;
            let mut emb = Vec::with_capacity(2560);

            for (j, id) in ids.iter().enumerate() {
                let p = (off + j + 2).min(2561) * 512;
                for k in 0..512 {
                    emb.push(self.tokens[id * 512 + k] + self.positions[p + k]);
                }
            }
            let fast;
            let (y, guess) = if let Some(replay) = self.replay.as_mut() {
                fast = replay.run(&cross, &emb, off)?;
                fast.split_at(5)
            } else {
                let n = if off <= 123 {
                    128
                } else if off <= 507 {
                    512
                } else {
                    2565
                };
                if n != prev {
                    if let std::collections::btree_map::Entry::Vacant(e) = self.blocks.entry(n) {
                        e.insert(Block::new(&self.f, &self.w, n)?);
                    }
                    let mut state = vec![0f32; 12 * 16 * n * 32];
                    if prev != 0 {
                        let mut small = Tensor::from_array((
                            [12, 16, prev, 32],
                            vec![0f32; 12 * 16 * prev * 32],
                        ))
                        .map_err(fail)?;
                        copy(env, &self.blocks[&prev].updated, &mut small)?;
                        for (a, b) in state.chunks_mut(n * 32).zip(
                            small
                                .try_extract_tensor::<f32>()
                                .map_err(fail)?
                                .1
                                .chunks(prev * 32),
                        ) {
                            a[..b.len()].copy_from_slice(b);
                        }
                    }
                    let b = self.blocks.get_mut(&n).unwrap();
                    copy(
                        env,
                        &Tensor::from_array(([12, 16, n, 32], state)).map_err(fail)?,
                        &mut b.cache,
                    )?;
                    for j in 0..12 {
                        let src = Tensor::from_array((
                            [16, 144, 32],
                            projected[j]
                                .try_extract_tensor::<f32>()
                                .map_err(fail)?
                                .1
                                .to_vec(),
                        ))
                        .map_err(fail)?;
                        copy(env, &src, &mut b.inputs[j + 2])?;
                    }
                    prev = n;
                }
                let b = self.blocks.get_mut(&n).unwrap();
                let mut mask = vec![0f32; 5 * (n + 5)];
                for j in 0..5 {
                    let row = &mut mask[j * (n + 5)..(j + 1) * (n + 5)];
                    row[off..n].fill(f32::NEG_INFINITY);
                    row[n + j + 1..].fill(f32::NEG_INFINITY);
                }
                let mut shift = (0..n as i32).collect::<Vec<_>>();
                for j in 0..5 {
                    shift[off + j] = (n + j) as i32;
                }
                copy(
                    env,
                    &Tensor::from_array(([5, 512], emb)).map_err(fail)?,
                    &mut b.inputs[0],
                )?;
                copy(
                    env,
                    &Tensor::from_array(([5, n + 5], mask)).map_err(fail)?,
                    &mut b.inputs[1],
                )?;
                copy(
                    env,
                    &Tensor::from_array(([n], shift)).map_err(fail)?,
                    &mut b.shift,
                )?;
                b.session.run_binding(&b.io).map_err(fail)?;
                copy(env, &b.updated, &mut b.cache)?;
                copy(env, &b.ids, &mut result)?;
                copy(env, &b.draft, &mut draft)?;
                let y = result.try_extract_tensor::<i64>().map_err(fail)?.1;
                let guess = draft.try_extract_tensor::<i64>().map_err(fail)?.1;
                (y, guess)
            };
            let mut j = 0;
            while off > 0 && j < 4 && y[j] as usize == ids[j + 1] && y[j] != 2 {
                j += 1;
            }
            let prev_len = hist.len();
            hist.extend(y[..(j + 1).min(2560 - off)].iter().map(|v| *v as usize));
            if y.iter().any(|&v| v as usize >= self.table.len()) {
                return Err(fail("invalid token index"));
            }
            ids[0] = y[j] as usize;
            for k in 0..4 {
                ids[k + 1] = *self
                    .draft
                    .get(guess[4 * j + k] as usize)
                    .ok_or_else(|| fail("invalid draft index"))?
                    as usize;
            }
            if crate::formula::should_stop_early(&self.table, &hist, prev_len, it) {
                break;
            }
        }
        Ok(hist.into_iter().map(|id| self.table[id]).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inset_preserves_a_constant_crop() {
        let x = vec![1.0; 384 * 384];
        assert_eq!(inset(&x), x);
    }

    #[test]
    fn inset_replicates_edges() {
        let x = (0..384 * 384).map(|n| n as f32).collect::<Vec<_>>();
        let out = inset(&x);
        assert_eq!(out[0], out[8 * 384 + 8]);
        assert_eq!(out[384 * 384 - 1], out[375 * 384 + 375]);
        assert!(out[0] > x[0] && out[0] < x[385]);
    }
}
