"""One-time comparisons for auto-selected DirectML and WebGPU sessions."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
import threading
import time
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from statistics import median

import numpy as np
import onnxruntime as ort
from loguru import logger

from rapid_doc.utils.cache import cache_root

# Near ties favor the CPU. Do not retain model inputs or outputs in the cache.
GPU_RATIO = 0.90
MAX_AGE = 30 * 86400


@lru_cache(maxsize=1)
def _hardware():
    identity = [platform.platform(), platform.processor(), platform.machine(), os.cpu_count()]
    if hasattr(os, "sched_getaffinity"):
        identity.append(len(os.sched_getaffinity(0)))
    if os.name == "nt":
        import winreg

        display = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, display) as root:
            for i in range(winreg.QueryInfoKey(root)[0]):
                subkey = winreg.EnumKey(root, i)
                if not subkey.isdigit():
                    continue
                with winreg.OpenKey(root, subkey) as adapter:
                    for key in ("DriverDesc", "DriverVersion"):
                        try:
                            identity.append(winreg.QueryValueEx(adapter, key)[0])
                        except FileNotFoundError:
                            pass
    elif platform.system() == "Linux":
        for device in sorted(Path("/sys/class/drm").glob("card[0-9]*/device")):
            for field in ("vendor", "device", "driver/module/version"):
                if (device / field).is_file():
                    identity.append((device / field).read_text().strip())
    return identity


def _cache_path(model, mode, config, options):
    if isinstance(model, bytes):
        stamp = hashlib.sha256(model).hexdigest()
    else:
        file = Path(model).resolve()
        stat = file.stat()
        stamp = (str(file), stat.st_size, stat.st_mtime_ns)
    plugin = metadata.version("onnxruntime-ep-webgpu") if mode == "webgpu" else None
    if mode.startswith("openvino:"):
        plugin = metadata.version("onnxruntime-ep-openvino")
    fingerprint = (2, mode, stamp, _hardware(), ort.__version__, plugin, str(config),
                   options.intra_op_num_threads, options.inter_op_num_threads,
                   options.enable_cpu_mem_arena, GPU_RATIO,
                   os.getenv("OMP_NUM_THREADS"), os.getenv("CUDA_VISIBLE_DEVICES"))
    key = hashlib.sha256(json.dumps(fingerprint).encode()).hexdigest()
    directory = os.getenv("RAPID_DOC_CALIBRATION_DIR")
    return (Path(directory) if directory else cache_root() / "calibration") / (key + ".json")


def _read(path):
    if not path:
        return None
    try:
        if not 0 <= time.time() - path.stat().st_mtime < MAX_AGE:
            return None
        with path.open(encoding="utf8") as stream:
            data = json.loads(stream.read(1024))
        if isinstance(data, dict) and data.get("decision") in ("gpu", "cpu"):
            return data["decision"]
    except (OSError, ValueError):
        pass
    return None


def _write(path, data):
    if not path:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as stream:
            temp = Path(stream.name)
            json.dump(data, stream)
        try:
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    except OSError as exc:
        logger.debug("Cannot save ORT calibration: {}", exc)


def _agree(cpu, gpu):
    if len(cpu) != len(gpu):
        return False
    for left, right in zip(cpu, gpu):
        if left.shape != right.shape or left.dtype != right.dtype:
            return False
        if left.dtype.kind == "f":
            # Limit temporary allocations for large layout masks.
            a, b = left.ravel(), right.ravel()
            for i in range(0, a.size, 262144):
                if not np.allclose(a[i:i+262144], b[i:i+262144], rtol=1e-3, atol=1e-4):
                    return False
        elif not np.array_equal(left, right):
            return False
    return True


def _measure(session, args, kwargs, first=None):
    def timed_run():
        start = time.perf_counter()
        session.run(*args, **kwargs)
        return (time.perf_counter() - start) * 1000

    if first is None:
        return timed_run()
    return median((first, timed_run(), timed_run()))


class _CalibratingSession:
    """Keep metadata available until the first real feed determines the winner."""

    def __init__(self, gpu, cpu_factory, cache, label, check=None):
        self._session = gpu
        self._cpu_factory = cpu_factory
        self._cache = cache
        self._label = label
        self._check = check
        self._lock = threading.Lock()

    def __getattr__(self, key):
        return getattr(self._session, key)

    def _use_cpu(self, cpu):
        # With ORT DirectML 1.24.4, destroying one DML session can crash the
        # next run of a sibling session. Keep it alive until this model closes.
        if "DmlExecutionProvider" in self._session.get_providers():
            self._inactive_dml = self._session
        self._session = cpu

    def run(self, *args, **kwargs):
        if self._cpu_factory is not None:
            with self._lock:
                if self._cpu_factory is not None:
                    return self._choose(args, kwargs)
        return self._session.run(*args, **kwargs)

    def _choose(self, args, kwargs):
        # Multiple OCR instances can be constructed before any sees an input.
        decision = _read(self._cache)
        if decision:
            if decision == "cpu":
                self._use_cpu(self._cpu_factory())
            self._cpu_factory = None
            logger.info("{} cached selection: {}", self._label, decision)
            return self._session.run(*args, **kwargs)
        cpu = self._cpu_factory()
        reference = cpu.run(*args, **kwargs)
        gpu = self._session
        try:
            candidate = gpu.run(*args, **kwargs)
            if self._check is None:
                matches = _agree(reference, candidate)
            else:
                feed = args[1] if len(args) > 1 else kwargs["input_feed"]
                matches = self._check(cpu, feed, reference, candidate)
                if matches is None:
                    # An empty page cannot establish agreement on real detections.
                    # Reuse both sessions and try again on the next feed.
                    self._cpu_factory = lambda: cpu
                    return reference
            if not matches:
                logger.warning("{} calibration outputs differ, using CPU", self._label)
                _write(self._cache, {"decision": "cpu", "reason": "output_mismatch"})
            else:
                cpu_ms = _measure(cpu, args, kwargs)
                gpu_ms = _measure(gpu, args, kwargs)
                # Warmup already ran above. Repeat noisy short runs and close calls.
                if min(cpu_ms, gpu_ms) < 5 or cpu_ms * .65 < gpu_ms < cpu_ms * 1.25:
                    cpu_ms = _measure(cpu, args, kwargs, cpu_ms)
                    gpu_ms = _measure(gpu, args, kwargs, gpu_ms)
                decision = "gpu" if gpu_ms < cpu_ms * GPU_RATIO else "cpu"
                logger.info("{} calibration: CPU {:.2f} ms, GPU {:.2f} ms, selected {}",
                            self._label, cpu_ms, gpu_ms, decision)
                _write(self._cache, dict(cpu_ms=cpu_ms, gpu_ms=gpu_ms, decision=decision))
                if decision == "gpu":
                    self._cpu_factory = None
                    return candidate
        except Exception as exc:
            logger.warning("{} GPU calibration failed, using CPU: {}", self._label, exc)
        self._use_cpu(cpu)
        self._cpu_factory = None
        return reference


def calibration_enabled():
    return os.getenv("RAPID_DOC_CALIBRATION", "1").lower() not in ("0", "off", "false")


def calibrated_session(model, mode, cfg, options, gpu_factory, cpu_factory, label, check=None):
    """Only the first real input is timed. Explicit providers bypass this path."""
    if not calibration_enabled():
        return gpu_factory()
    try:
        cache = _cache_path(model, mode, cfg if check is None else (cfg, check.cache_key), options)
    except (OSError, RuntimeError, metadata.PackageNotFoundError):
        cache = None
    decision = _read(cache)
    if decision:
        logger.info("{} cached selection: {}", label, decision)
        return cpu_factory() if decision == "cpu" else gpu_factory()
    return _CalibratingSession(gpu_factory(), cpu_factory, cache, label, check)
