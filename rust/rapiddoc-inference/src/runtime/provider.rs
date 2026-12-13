//! Per-model provider selection. The ORT environment itself is process-wide.
use crate::{Device, error, calibration_cache as cache};
use ort::{
    environment::Environment,
    session::{Session, SessionOutputs, builder::SessionBuilder},
};
use rapiddoc_core::{Error, ErrorCode};
use std::{
    path::{Path, PathBuf},
    sync::Mutex,
    time::{Duration, Instant},
};

impl std::str::FromStr for Device {
    type Err = Error;
    fn from_str(value: &str) -> Result<Self, Error> {
        match value.trim().to_ascii_lowercase().as_str() {
            "cpu" => Ok(Self::Cpu),
            "auto" => Ok(Self::Auto),
            "cuda" | "cuda:0" => Ok(Self::Cuda),
            "dml" | "directml" | "dml:0" | "directml:0" => Ok(Self::DirectML),
            "webgpu" => Ok(Self::WebGPU),
            _ => Err(error(
                ErrorCode::InvalidInput,
                "device must be cpu, auto, cuda, dml or webgpu (device 0 only)",
            )),
        }
    }
}
impl Device {
    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::DirectML => "dml",
            Self::WebGPU => "webgpu",
        }
    }
}

fn unavailable(e: impl ToString) -> Error {
    error(ErrorCode::DeviceUnavailable, e.to_string())
}

fn plugin(runtime: &Path) -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("RAPIDDOC_WEBGPU_LIBRARY").filter(|s| !s.is_empty()) {
        return Some(path.into());
    }
    let filename = format!(
        "{}onnxruntime_providers_webgpu{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    let dir = runtime.parent()?;
    let bundled = dir.join(&filename);
    if bundled.is_file() {
        return Some(bundled);
    }
    // pip installs the plugin alongside onnxruntime/capi, in its own package.
    if dir.ends_with("onnxruntime/capi") {
        let path = dir
            .parent()?
            .parent()?
            .join("onnxruntime_ep_webgpu")
            .join(filename);
        return path.is_file().then_some(path);
    }
    None
}

pub(super) fn detect(runtime: &Path) -> Device {
    #[cfg(any(feature = "cuda", windows))]
    use ort::ep::ExecutionProvider;
    #[cfg(feature = "cuda")]
    if ort::ep::CUDA::is_available().unwrap_or(false) {
        return Device::Cuda;
    }
    #[cfg(windows)]
    if ort::ep::DirectML::is_available().unwrap_or(false) {
        return Device::DirectML;
    }
    if plugin(runtime).is_some() {
        Device::WebGPU
    } else {
        Device::Cpu
    }
}

pub(super) fn configure(
    builder: SessionBuilder,
    env: &Environment,
    runtime: &Path,
    device: Device,
) -> Result<SessionBuilder, Error> {
    match device {
        Device::Cpu => Ok(builder),
        #[cfg(feature = "cuda")]
        Device::Cuda => builder
            .with_execution_providers([ort::ep::CUDA::default().build().error_on_failure()])
            .map_err(unavailable),
        #[cfg(windows)]
        Device::DirectML => builder
            .with_memory_pattern(false)
            .and_then(|b| b.with_parallel_execution(false))
            .and_then(|b| {
                b.with_execution_providers([ort::ep::DirectML::default()
                    .with_device_id(0)
                    .build()
                    .error_on_failure()])
            })
            .map_err(unavailable),
        Device::WebGPU => {
            static REGISTERED: Mutex<Option<PathBuf>> = Mutex::new(None);
            let path = plugin(runtime)
                .ok_or_else(|| unavailable("WebGPU plugin missing; set RAPIDDOC_WEBGPU_LIBRARY"))?
                .canonicalize()
                .map_err(unavailable)?;
            let mut loaded = REGISTERED
                .lock()
                .map_err(|_| unavailable("WebGPU registration lock poisoned"))?;
            if let Some(active) = loaded.as_ref() {
                if *active != path {
                    return Err(unavailable(
                        "Cannot switch WebGPU libraries in one ORT environment",
                    ));
                }
            } else {
                env.register_ep_library("webgpu", &path)
                    .map_err(unavailable)?;
                *loaded = Some(path);
            }
            let gpu = env
                .devices()
                .find(|d| {
                    d.ep().ok() == Some("WebGpuExecutionProvider")
                        && d.hardware_device().ty() == ort::memory::DeviceType::GPU
                })
                .ok_or_else(|| unavailable("WebGPU plugin found no hardware GPU"))?;
            let options = [
                ("preferredLayout", "NHWC"),
                ("enableGraphCapture", "0"),
                ("powerPreference", "high-performance"),
            ]
            .map(|(k, v)| (format!("WebGpuExecutionProvider.{k}"), v.to_owned()));
            builder
                .with_devices([gpu], Some(&options))
                .map_err(unavailable)
        }
        _ => Err(unavailable(format!(
            "{} unavailable in this build",
            device.name()
        ))),
    }
}

// Match the validated catalog hash even when a host renames the model.
fn partition(
    device: Device,
    path: &Path,
    sha: &str,
    cpu: &SessionBuilder,
) -> Result<Option<(Vec<u8>, Vec<u8>)>, Error> {
    if !matches!(device, Device::WebGPU | Device::DirectML) {
        return Ok(None);
    }
    let catalog = crate::model_store::Catalog::bundled().map_err(unavailable)?;
    let Some(id) = catalog.graph_id(sha) else {
        return Ok(None);
    };
    let source = || std::fs::read(path).map_err(|e| error(ErrorCode::ModelMissing, e));
    match id {
        "pp_formulanet_plus_m" | "pp_formulanet_plus_l" | "pp_formulanet_plus_s" => {
            let project = crate::onnx::projection_enabled(sha);
            crate::onnx::formula_split(source()?, project).map(Some)
        }
        "slanet_plus" => {
            // Move fixed Loop inputs (including its boolean condition) into
            // the decoder. Only dynamic FP32 features cross the boundary.
            let (encoder, decoder) = crate::onnx::slanet_split(source()?)?;
            let folded = crate::onnx::optimize_with_ort(cpu.clone(), &encoder)?;
            let graph = crate::onnx::slanet_finish(encoder, decoder, folded)?;
            Ok(Some((
                graph.encoder,
                graph
                    .decoder
                    .ok_or_else(|| unavailable("Missing SLANet decoder"))?,
            )))
        }
        _ => Ok(None),
    }
}

pub(super) fn open(
    builder: SessionBuilder,
    env: &Environment,
    runtime: &Path,
    path: &Path,
    request: Device,
    sha: &str,
    threads: usize,
    cpu_spinning: bool,
) -> Result<(Session, Option<Session>, Device, Calibration), Error> {
    // Apply only to CPU sessions, including calibration and auto fallback.
    // The accelerator must keep its original session options.
    let cpu_builder = || {
        builder.clone()
            .with_intra_op_spinning(cpu_spinning)
            .and_then(|b| b.with_inter_op_spinning(cpu_spinning))
            .map_err(unavailable)
    };
    let auto = request == Device::Auto;
    let device = if auto { detect(runtime) } else { request };
    if device != Device::Cpu {
        let result = (|| {
            let mut calibration = Calibration::default();
            let calibrate = auto
                && matches!(device, Device::DirectML | Device::WebGPU)
                && !matches!(
                    std::env::var("RAPID_DOC_CALIBRATION")
                        .unwrap_or_default()
                        .to_ascii_lowercase()
                        .as_str(),
                    "0" | "false" | "off"
                );

            let key = if calibrate {
                let lib = if device == Device::WebGPU {
                    plugin(runtime)
                } else {
                    None
                };
                cache::key(runtime, lib.as_deref(), device.name(), sha, threads, cpu_spinning)
            } else {
                None
            };
            // V4 decisions depend on the caller's postprocessing threshold and
            // shape mode, which are only available at the first page.
            let raw = key.as_deref().and_then(|key| cache::path(key, "raw"));
            let known = crate::model_store::Catalog::bundled().ok()
                .and_then(|c| c.graph_id(sha).map(str::to_owned));
            let cached = if known.as_deref() == Some("pp_doclayoutv4") {
                None
            } else {
                raw.as_deref().and_then(cache::read)
            };
            if cached == Some(false) && !crate::onnx::projection_enabled(sha) {
                let session = cpu_builder()?
                    .commit_from_file(path)
                    .map_err(unavailable)?;
                eprintln!("rapiddoc: cached cpu for {}", path.display());
                return Ok((session, None, Device::Cpu, calibration));
            }
            let prepare = |split: Option<(Vec<u8>, Vec<u8>)>| {
                let decoder = split.as_ref().map(|(_, decoder)| {
                    builder.clone().commit_from_memory(decoder).map_err(unavailable)
                }).transpose()?;
                Ok::<_, Error>((split, decoder))
            };
            let project = crate::onnx::projection_enabled(sha)
                && matches!(device, Device::WebGPU | Device::DirectML);
            let prepared = partition(device, path, sha, &builder).and_then(prepare);
            let (split, decoder) = match prepared {
                Err(e) if project => {
                    eprintln!("rapiddoc: projection failed, retrying original split: {}", e.message);
                    let source = std::fs::read(path).map_err(|e| error(ErrorCode::ModelMissing, e))?;
                    prepare(Some(crate::onnx::formula_split(source, false)?))?
                }
                Ok(pair) if project => {
                    eprintln!("rapiddoc: CPU decoder projection moved outside Loop");
                    pair
                }
                other => other?,
            };
            let load = |b: &mut SessionBuilder| match split.as_ref() {
                Some((encoder, _)) => b.commit_from_memory(encoder).map_err(unavailable),
                None => b.commit_from_file(path).map_err(unavailable),
            };
            if cached == Some(false) {
                return Ok((load(&mut cpu_builder()?)?, decoder, Device::Cpu, calibration));
            }
            let mut gpu = configure(builder.clone(), env, runtime, device)?;

            if calibrate && cached.is_none() {
                calibration.key = key;
                calibration.cpu = Some(load(&mut cpu_builder()?)?);
            } else if cached == Some(true) {
                eprintln!("rapiddoc: cached {} for {}", device.name(), path.display());
                if device == Device::DirectML && known.as_ref().is_none_or(|id| id.contains("_rec"))
                {
                    calibration.wide_cpu = Some(load(&mut cpu_builder()?)?);
                }
            }
            Ok::<_, Error>((load(&mut gpu)?, decoder, device, calibration))
        })();
        match result {
            Ok(loaded) => return Ok(loaded),
            Err(e) if auto => eprintln!(
                "rapiddoc: {} initialization failed for {}, using CPU: {}",
                device.name(),
                path.display(),
                e.message
            ),
            Err(e) => return Err(e),
        }
    }
    let mut builder = cpu_builder()?;
    if crate::onnx::projection_enabled(sha) {
        let optimized = std::fs::read(path)
            .map_err(|e| error(ErrorCode::ModelMissing, e))
            .and_then(crate::onnx::project_source)
            .and_then(|bytes| builder.clone().commit_from_memory(&bytes).map_err(unavailable));
        match optimized {
            Ok(cpu) => {
                eprintln!("rapiddoc: CPU formula projection moved outside Loop");
                return Ok((cpu, None, Device::Cpu, Calibration::default()));
            }
            Err(e) => eprintln!("rapiddoc: formula projection failed, using original graph: {}", e.message),
        }
    }
    let cpu = builder
        .commit_from_file(path)
        .map_err(|e| error(ErrorCode::InvalidInput, e))?;
    Ok((cpu, None, Device::Cpu, Calibration::default()))
}

#[derive(Default)]
pub(super) struct Calibration {
    key: Option<String>,
    cpu: Option<Session>,
    pub(super) ctc: bool,
    wide_cpu: Option<Session>,
    // Dropping a DML session can invalidate a sibling session on ORT 1.24.4.
    inactive_dml: Option<Session>,
}

fn agree(cpu: &SessionOutputs<'_>, gpu: &SessionOutputs<'_>) -> bool {
    cpu.len() == gpu.len()
        && cpu.iter().all(|(name, a)| {
            let Some(b) = gpu.get(name) else {
                return false;
            };
            if a.dtype() != b.dtype() {
                return false;
            }
            if let (Ok((_, left)), Ok((_, right))) =
                (a.try_extract_tensor::<f32>(), b.try_extract_tensor::<f32>())
            {
                return left.iter().zip(right).all(|(x, y)| {
                    x.is_finite() && y.is_finite() && (x - y).abs() <= 1e-4 + 1e-3 * x.abs()
                });
            }
            exact::<i64>(&a, b) || exact::<i32>(&a, b) || exact::<u8>(&a, b)
        })
}

fn exact<T: ort::value::PrimitiveTensorElementType + Eq>(
    a: &ort::value::DynValue,
    b: &ort::value::DynValue,
) -> bool {
    matches!((a.try_extract_tensor::<T>(), b.try_extract_tensor::<T>()),
             (Ok((_, x)), Ok((_, y))) if x == y)
}

impl Calibration {
    // New widths can trigger seconds of DML compilation per OCR batch.
    // Keep the first standard-width batch available for calibration.
    pub(super) fn wide_recognizer(&mut self, device: Device, width: usize) -> Option<&mut Session> {
        if self.ctc && device == Device::DirectML && width > 320 {
            self.wide_cpu.as_mut().or(self.cpu.as_mut())
        } else {
            None
        }
    }

    pub(super) fn choose(
        &mut self,
        current: &mut Session,
        device: &mut Device,
        run: impl for<'a> Fn(&'a mut Session) -> ort::Result<SessionOutputs<'a>>,
    ) -> Result<(), Error> {
        self.choose_checked(current, device, None, usize::MAX, run)
    }

    pub(super) fn choose_checked(
        &mut self,
        current: &mut Session,
        device: &mut Device,
        check: Option<&crate::layout_v4::Check<'_>>,
        limit: usize,
        run: impl for<'a> Fn(&'a mut Session) -> ort::Result<SessionOutputs<'a>>,
    ) -> Result<(), Error> {
        let Some(cpu) = self.cpu.as_mut() else {
            return Ok(());
        };
        let file = self.key.as_deref().and_then(|key| {
            let scope = check.map_or_else(
                || "raw".to_string(),
                |c| format!("layout-v4|{}|{}", c.threshold, c.mode),
            );
            cache::path(key, &scope)
        });
        let cached = file.as_deref().and_then(cache::read);
        let mut persist = cached.is_none();
        let faster = if let Some(hit) = cached {
            eprintln!("rapiddoc: using cached calibration");
            hit
        } else {
            let matches = {
                let reference = run(cpu).map_err(|e| error(ErrorCode::InvalidInput, e))?;
                match run(current) {
                    Ok(candidate) => {
                        if let Some(check) = check {
                            match check.compare(&reference, &candidate, limit) {
                                Ok(Some(equal)) => equal,
                                Ok(None) => return Ok(()),
                                Err(e) => {
                                    persist = false;
                                    eprintln!("rapiddoc: layout calibration failed: {}", e.message);
                                    false
                                }
                            }
                        } else {
                            agree(&reference, &candidate)
                        }
                    }
                    Err(e) => {
                        persist = false;
                        eprintln!("rapiddoc: {} probe failed: {e}", device.name());
                        false
                    }
                }
            };
            if matches {
                let time = |s: &mut Session| -> ort::Result<Duration> {
                    let start = Instant::now();
                    drop(run(s)?);
                    Ok(start.elapsed())
                };
                let mut trial = || -> ort::Result<bool> {
                    let mut baseline = time(cpu)?;
                    let mut gpu = time(current)?;
                    if repeat(baseline, gpu) {
                        let median = |s: &mut Session, first: Duration| -> ort::Result<Duration> {
                            let mut times = [first, time(s)?, time(s)?];
                            times.sort_unstable();
                            Ok(times[1])
                        };
                        baseline = median(cpu, baseline)?;
                        gpu = median(current, gpu)?;
                    }
                    eprintln!(
                        "rapiddoc: calibrated CPU {baseline:?}, {} {gpu:?}",
                        device.name()
                    );
                    Ok(gpu < baseline.mul_f64(0.9))
                };

                trial().unwrap_or_else(|e| {
                    persist = false;
                    eprintln!("rapiddoc: timing failed: {e}");
                    false
                })
            } else {
                false
            }
        };
        if let Some(path) = file.filter(|_| persist) {
            // Read-only deployments keep the decision in this session.
            let _ = cache::write(&path, faster);
        }
        if !faster {
            std::mem::swap(current, cpu);
            if *device == Device::DirectML {
                self.inactive_dml = self.cpu.take();
            }
            *device = Device::Cpu;
        } else if self.ctc && *device == Device::DirectML {
            self.wide_cpu = self.cpu.take();
        }
        self.cpu = None;
        eprintln!("rapiddoc: calibration selected {}", device.name());
        Ok(())
    }
}

fn repeat(cpu: Duration, gpu: Duration) -> bool {
    cpu.min(gpu) < Duration::from_millis(5) || (gpu > cpu.mul_f64(0.65) && gpu < cpu.mul_f64(1.25))
}

#[test]
fn short_or_close_trials_need_a_median() {
    let ms = Duration::from_millis;
    assert!(repeat(ms(10), ms(4)));
    assert!(repeat(ms(100), ms(89)));
    assert!(repeat(ms(100), ms(110)));
    assert!(!repeat(ms(100), ms(50)));
    assert!(!repeat(ms(100), ms(145)));
}
