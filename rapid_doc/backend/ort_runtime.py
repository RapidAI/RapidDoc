"""Shared ONNX Runtime device selection and session construction."""
from contextlib import ExitStack, contextmanager, suppress
import importlib.util
import os
import sys
from tempfile import TemporaryFile
import threading
from pathlib import Path

import onnxruntime as ort
from loguru import logger

from rapid_doc.utils.cache import cache_root
from rapid_doc.utils.device_env import DEFAULT_DEVICE, device_from_env

CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"
DML = "DmlExecutionProvider"
WEBGPU = "WebGpuExecutionProvider"
CANN = "CANNExecutionProvider"

_webgpu_lock = threading.Lock()
_registered_pid = None


_openvino_lock = threading.Lock()
_openvino_pid = None


def _openvino_devices():
    global _openvino_pid
    try:
        import onnxruntime_ep_openvino as plugin
    except ImportError as exc:
        raise RuntimeError("Install rapid-doc[openvino] to use the OpenVINO EP") from exc
    expected = plugin.get_ep_name()
    with _openvino_lock:
        if _openvino_pid != os.getpid():
            ort.register_execution_provider_library("openvino", plugin.get_library_path())
            _openvino_pid = os.getpid()
        devices = [ep for ep in ort.get_ep_devices() if ep.ep_name == expected]
    return expected, devices


def _openvino_session(source, options, mode, cfg):
    target = mode.partition(":")[2].upper() or "CPU"
    if target not in ("CPU", "GPU", "NPU"):
        raise ValueError(f"Invalid OpenVINO target: {target}")
    expected, devices = _openvino_devices()
    device = next((ep for ep in devices if ep.device.type == getattr(ort.OrtHardwareDeviceType, target)), None)
    if device is None:
        raise RuntimeError(f"OpenVINO {target} device unavailable")
    options.add_provider_for_devices([device], dict(cfg.get("openvino_ep_cfg") or {}))
    session = ort.InferenceSession(source, sess_options=options)
    return check_provider(session, expected, mode)


@contextmanager
def _filter_macos_webgpu_registration_warning():
    """仅在首次注册期间过滤 macOS ORT 与 WebGPU 插件共用遥测类的重名提示，保留其他诊断。"""
    if sys.platform != "darwin" or os.environ.get("OBJC_DEBUG_DUPLICATE_CLASSES") == "YES":
        yield
        return

    with ExitStack() as stack:
        try:
            inheritable = os.get_inheritable(2)
            saved_stderr = os.dup(2)
            stack.callback(os.close, saved_stderr)
            captured = stack.enter_context(TemporaryFile())
            os.dup2(captured.fileno(), 2, inheritable=inheritable)
        except OSError:
            yield
            return
        try:
            yield
        finally:
            os.dup2(saved_stderr, 2, inheritable=inheritable)
            with suppress(OSError), os.fdopen(saved_stderr, "wb", closefd=False) as stderr:
                captured.seek(0)
                for line in captured:
                    if (
                        line.startswith(b"objc[")
                        and b"]: Class MATStreamingSessionDelegate is implemented in both " in line
                        and b"onnxruntime_pybind11_state.so" in line
                        and b"libonnxruntime_providers_webgpu.dylib" in line
                    ):
                        continue
                    stderr.write(line)


def _attach_webgpu(options):
    global _registered_pid
    with _webgpu_lock:
        if _registered_pid != os.getpid():
            import onnxruntime_ep_webgpu as plugin

            with _filter_macos_webgpu_registration_warning():
                ort.register_execution_provider_library("webgpu", plugin.get_library_path())
            _registered_pid = os.getpid()
        devices = [ep for ep in ort.get_ep_devices()
                   if ep.ep_name == WEBGPU
                   and ep.device.type == ort.OrtHardwareDeviceType.GPU
                   and ep.device.vendor_id]
        if not devices:
            raise RuntimeError("No WebGPU hardware adapter found. Check the GPU driver and Vulkan/D3D12 support.")
        options.add_provider_for_devices([devices[0]], {
            "preferredLayout": "NHWC", "enableGraphCapture": "0", "powerPreference": "high-performance",
        })


class _SerializedSession(ort.InferenceSession):
    def __init__(self, path, options, providers, lock):
        self._run_lock = lock
        super().__init__(path, sess_options=options, providers=providers)

    def run(self, *args, **kwargs):
        with self._run_lock:
            return super().run(*args, **kwargs)


def auto_device():
    """A listed EP is only a candidate. Verify actual loading for each model."""
    try:
        available = ort.get_available_providers()
    except Exception as exc:
        logger.warning("Cannot enumerate ORT providers, using CPU: {}", exc)
        return "cpu"
    if CUDA in available:
        return "cuda"
    if DML in available:
        return "dml"
    try:
        if WEBGPU in available or importlib.util.find_spec("onnxruntime_ep_webgpu") is not None:
            return "webgpu"
    except (ImportError, ValueError) as exc:
        logger.warning("WebGPU discovery failed: {}", exc)
    try:
        if importlib.util.find_spec("onnxruntime_ep_openvino") is not None:
            _, devices = _openvino_devices()
            for target in ("GPU", "CPU"):
                if any(ep.device.type == getattr(ort.OrtHardwareDeviceType, target) for ep in devices):
                    return f"openvino:{target.lower()}"
    except Exception as exc:
        logger.warning("OpenVINO discovery failed, using CPU: {}", exc)
    return "cpu"


def check_provider(session, expected, path):
    if expected not in session.get_providers():
        raise RuntimeError(f"Failed to initialize {expected} for {path}")
    return session


def create_gpu_session(path, options, device, cfg=None):
    cfg = cfg or {}
    kind, _, index = device.partition(":")
    if device == "webgpu":
        _attach_webgpu(options)
        expected = WEBGPU
        providers = None
        lock = _webgpu_lock
    elif kind in ("dml", "directml"):
        expected = DML
        if expected not in ort.get_available_providers():
            raise RuntimeError("DirectML unavailable. Install rapid-doc[directml] in a separate Windows environment.")
        if sys.platform == "win32" and hasattr(ort, "set_default_logger_severity"):
            # Windows DirectML/WinML 通过 ORT 默认日志重复输出设备号告警，单会话日志等级无法屏蔽。
            ort.set_default_logger_severity(3)
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        params = dict(cfg.get("dml_ep_cfg") or cfg.get("dm_ep_cfg") or {})
        if index:
            params["device_id"] = int(index)
        providers = [(DML, params) if params else DML, CPU]
        lock = threading.Lock()
    else:
        raise ValueError(f"Unknown GPU device: {device}")
    session = _SerializedSession(path if isinstance(path, bytes) else str(path), options, providers, lock)
    return check_provider(session, expected, "in-memory graph" if isinstance(path, bytes) else path)


def session_options(cfg):
    options = ort.SessionOptions()
    options.log_severity_level = 4
    options.enable_cpu_mem_arena = cfg.get("enable_cpu_mem_arena", False)
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    for name in ("intra_op_num_threads", "inter_op_num_threads"):
        count = cfg.get(name, -1)
        if 1 <= count <= (os.cpu_count() or 1):
            setattr(options, name, count)
    return options


def requested_device(cfg):
    mode = cfg.get("openvino_device") or device_from_env()
    if mode:
        return mode
    for flag, name in (("use_cann", "npu"), ("use_dml", "dml"), ("use_cuda", "cuda")):
        if cfg.get(flag):
            return name
    return DEFAULT_DEVICE


def create_model_session(path, options_factory=None, cfg=None, *, cuda_factory=None, device=None,
                         cpu_session=None, calibration_check=None):
    """Only auto mode retries initialization or calibrates the first feed."""
    cfg = cfg or {}
    requested = device or requested_device(cfg)
    source = path if isinstance(path, bytes) else str(path)
    label = "in-memory graph" if isinstance(path, bytes) else Path(path).name
    cpu = [(CPU, dict(cfg.get("cpu_ep_cfg") or {}))]

    def make_options():
        return options_factory() if options_factory else session_options(cfg)

    def open_session(mode, options=None):
        if mode == "cpu" and cpu_session is not None:
            return cpu_session
        if options is None:
            options = make_options()
        kind, _, index = mode.partition(":")
        if kind == "openvino":
            return _openvino_session(source, options, mode, cfg)
        if kind == "coreml":
            provider = "CoreMLExecutionProvider"
            if provider in ort.get_available_providers():
                params = dict(cfg.get("coreml_ep_cfg") or {})
                # ORT creates this directory. An explicit empty string disables caching.
                if "ModelCacheDirectory" not in params:
                    params["ModelCacheDirectory"] = str(cache_root() / "coreml")
                providers = [(provider, params), *cpu]
                return ort.InferenceSession(source, sess_options=options, providers=providers)
        if kind in ("dml", "directml", "webgpu"):
            return create_gpu_session(path, options, mode, cfg)
        if kind in ("cuda", "npu"):
            ep = CUDA if kind == "cuda" else CANN
            if ep not in ort.get_available_providers():
                raise RuntimeError(f"{ep} unavailable for {label}")
            params = dict(cfg.get("cuda_ep_cfg" if kind == "cuda" else "cann_ep_cfg") or {})
            if index:
                params["device_id"] = int(index)
            providers = [(ep, params), *cpu]
            if kind == "cuda" and cuda_factory:
                session = cuda_factory(options, providers)
            else:
                session = ort.InferenceSession(source, sess_options=options, providers=providers)
            return check_provider(session, ep, label)
        spinning = cfg.get("cpu_spinning", False)
        if not isinstance(spinning, bool):
            raise ValueError("cpu_spinning must be bool")
        for scope in ("intra_op", "inter_op"):
            options.add_session_config_entry(f"session.{scope}.allow_spinning", "1" if spinning else "0")
        return ort.InferenceSession(source, sess_options=options, providers=cpu)

    selected = auto_device() if requested == "auto" else requested
    try:
        if requested == "auto" and selected in ("dml", "webgpu", "openvino:gpu", "openvino:cpu"):
            from rapid_doc.backend.ort_calibration import calibrated_session

            options = make_options()
            session = calibrated_session(
                path, selected, cfg, options, lambda: open_session(selected, options),
                lambda: open_session("cpu"), label, calibration_check,
            )
        else:
            session = open_session(selected)
    except Exception as exc:
        if requested != "auto" or selected == "cpu":
            raise
        logger.warning("{} initialization failed for {}, using CPU: {}", selected, label, exc)
        session = open_session("cpu")
    logger.info("ORT {}: {}", label, session.get_providers())
    return session
