use super::{fail, Error, Weights};
use std::ffi::c_void;

type Create = unsafe extern "C" fn(*mut *mut c_void, *const *const f32, *const usize, usize) -> i32;
type Step = unsafe extern "C" fn(*mut c_void, *const f32, *const f32, i32, *mut i32) -> i32;
type Batch = unsafe extern "C" fn(
    *mut c_void,
    *const *const f32,
    i32,
    i32,
    *const f32,
    *const f32,
    *const i64,
    *mut i32,
    *mut i32,
) -> i32;
type Destroy = unsafe extern "C" fn(*mut c_void);

pub(super) struct Replay {
    ptr: *mut c_void,
    step: Step,
    batch: Option<Batch>,
    width: i32,
    destroy: Destroy,
    _lib: libloading::Library,
}
// SAFETY: exclusive access under Gpu's mutex. Each entry point selects device 0
// and runs synchronously on an owned stream, even after moving to a new thread.
unsafe impl Send for Replay {}
impl Drop for Replay {
    fn drop(&mut self) {
        // SAFETY: the handle is owned and the library is still alive.
        unsafe { (self.destroy)(self.ptr) }
    }
}
impl Replay {
    pub(super) fn open(
        w: &Weights,
        runtime: &std::path::Path,
        operators: &[std::path::PathBuf],
    ) -> Result<Option<Self>, Error> {
        if let Some(path) = std::env::var_os("RAPIDDOC_RAPIDFORMULA_CUDA_LIBRARY") {
            if path.is_empty() {
                return Ok(None);
            }
            return Self::load(w, std::path::Path::new(&path));
        }
        let name = if cfg!(windows) {
            "rapidformula_cuda.dll"
        } else {
            "librapidformula_cuda.so"
        };
        let bundled = operators
            .iter()
            .map(|p| p.as_path())
            .chain(std::iter::once(runtime))
            .map(|p| p.with_file_name(name))
            .find(|p| p.is_absolute() && p.is_file());
        match bundled {
            Some(path) => Self::load(w, &path).or_else(|err| {
                eprintln!(
                    "Bundled CUDA decoder unavailable, using ORT: {}",
                    err.message
                );
                Ok(None)
            }),
            None => Ok(None),
        }
    }
    fn load(w: &Weights, path: &std::path::Path) -> Result<Option<Self>, Error> {
        if !path.is_absolute() {
            return Err(fail("absolute CUDA library path required"));
        }
        let mut arrays = vec![];
        let mut add = |key: &str, len: usize| -> Result<(), Error> {
            let a = w.packed(key)?;
            if a.len() != len {
                return Err(fail(format!("invalid {key} size")));
            }
            arrays.push(a);
            Ok(())
        };
        let prefix = "step_decoder_model_decoder_";
        for suffix in ["weight", "bias"] {
            add(&format!("{prefix}layernorm_embedding_{suffix}"), 512)?;
        }
        for i in 0..6 {
            let p = format!("{prefix}layers_{i}_");
            for (j, kind) in ["self_attn", "encoder_attn", "final"].iter().enumerate() {
                for suffix in ["weight", "bias"] {
                    add(&format!("{p}{kind}_layer_norm_{suffix}"), 512)?;
                }
                if j == 0 {
                    add(&format!("qkv/{i}"), 512 * 1536)?;
                    add(&format!("bias/{i}"), 1536)?;
                }
                let names = [
                    "self_attn_out_proj",
                    "encoder_attn_q_proj",
                    "encoder_attn_out_proj",
                    "fc1",
                    "fc2",
                ];
                for k in [0..1, 1..3, 3..5][j].clone() {
                    add(
                        &format!("step_onnx::MatMul_{}_half", 670 + 8 * i + k),
                        512 * if k >= 3 { 2048 } else { 512 },
                    )?;
                    add(
                        &format!("{p}{}_bias", names[k]),
                        if k == 3 { 2048 } else { 512 },
                    )?;
                }
            }
        }
        for suffix in ["weight", "bias"] {
            add(&format!("{prefix}layer_norm_{suffix}"), 512)?;
        }
        add("step_onnx::MatMul_715_half", 512 * 15343)?;
        add("mapped", 15343 * 64)?;
        for (i, k, n) in [(0, 576, 384), (2, 384, 2048)] {
            add(&format!("transpose/draft_net.{i}.weight"), k * n)?;
            add(&format!("draft_net.{i}.bias"), n)?;
        }
        let data: Vec<_> = arrays.iter().map(|a| a.as_ptr()).collect();
        let sizes: Vec<_> = arrays.iter().map(Vec::len).collect();
        // SAFETY: user-specified trusted native library built from native/rapidformula_cuda.cu.
        // All arrays have their fixed expected sizes and are copied on create.
        unsafe {
            let lib = libloading::Library::new(path).map_err(fail)?;
            let create = *lib
                .get::<Create>(b"rapidformula_cuda_create_v1")
                .map_err(fail)?;
            let step = *lib
                .get::<Step>(b"rapidformula_cuda_step_v1")
                .map_err(fail)?;
            let destroy = *lib
                .get::<Destroy>(b"rapidformula_cuda_destroy_v1")
                .map_err(fail)?;
            let batch = lib
                .get::<Batch>(b"rapidformula_cuda_batch_v1")
                .ok()
                .map(|f| *f);
            let width = match std::env::var("RAPIDDOC_FORMULA_CUDA_BATCH").as_deref() {
                Ok("2") => 2,
                Ok("4") => 4,
                Ok("8") => 8,
                Ok("1") | Err(_) => 1,
                _ => return Err(fail("RAPIDDOC_FORMULA_CUDA_BATCH must be 1, 2, 4 or 8")),
            };
            let mut ptr = std::ptr::null_mut();
            let rc = create(&mut ptr, data.as_ptr(), sizes.as_ptr(), data.len());
            if rc != 0 || ptr.is_null() {
                return Err(fail(format!("CUDA init failed at {rc}")));
            }
            Ok(Some(Self {
                ptr,
                step,
                batch,
                width,
                destroy,
                _lib: lib,
            }))
        }
    }
    pub(super) fn supports_batch(&self) -> bool {
        self.batch.is_some() && self.width > 1
    }
    pub(super) fn decode_batch(
        &mut self,
        cross: &[Vec<f32>],
        tokens: &[f32],
        positions: &[f32],
        draft: &[i64],
        table: &[i64],
    ) -> Result<Vec<Vec<i64>>, Error> {
        let batch = self
            .batch
            .ok_or_else(|| fail("CUDA batch API unavailable"))?;
        let n = cross.len();
        if !(1..=32).contains(&n)
            || cross.iter().any(|x| x.len() != 12 * 144 * 512)
            || tokens.len() != 15343 * 512
            || positions.len() != 2562 * 512
            || draft.len() != 512
            || table.len() != 15343
        {
            return Err(fail("invalid CUDA batch tensors"));
        }
        let ptrs: Vec<_> = cross.iter().map(|x| x.as_ptr()).collect();
        let mut ids = vec![0i32; n * 2561];
        let mut lengths = vec![0i32; n];
        // SAFETY: fixed input and output sizes checked above. Plugin returns
        // synchronously and retains no references to the host slices.
        let rc = unsafe {
            batch(
                self.ptr,
                ptrs.as_ptr(),
                n as i32,
                self.width,
                tokens.as_ptr(),
                positions.as_ptr(),
                draft.as_ptr(),
                ids.as_mut_ptr(),
                lengths.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(fail(format!("CUDA batch failed at {rc}")));
        }
        ids.chunks_exact(2561)
            .zip(lengths)
            .map(|(row, len)| {
                if !(2..=2561).contains(&len) {
                    return Err(fail("invalid CUDA batch length"));
                }
                row[..len as usize]
                    .iter()
                    .map(|&id| {
                        table
                            .get(id as usize)
                            .copied()
                            .ok_or_else(|| fail("invalid CUDA token"))
                    })
                    .collect()
            })
            .collect()
    }
    pub(super) fn run(
        &mut self,
        cross: &[f32],
        emb: &[f32],
        offset: usize,
    ) -> Result<[i64; 25], Error> {
        if cross.len() != 12 * 144 * 512 || emb.len() != 2560 || offset >= 2560 {
            return Err(fail("invalid CUDA input"));
        }
        let mut out = [0i32; 25];
        // SAFETY: checked shapes, synchronous execution, output has 25 elements.
        let rc = unsafe {
            (self.step)(
                self.ptr,
                cross.as_ptr(),
                emb.as_ptr(),
                offset as i32,
                out.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(fail(format!("CUDA replay failed at {rc}")));
        }
        Ok(out.map(i64::from))
    }
}
