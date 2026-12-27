"""Document admission only. Model input grouping remains local to each file."""
import os
import subprocess
import sys
from pathlib import Path


def _read(path):
    try:
        return Path(path).read_text(encoding="ascii").strip()
    except OSError:
        return ""


def _cores():
    count = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        try:
            count = min(count, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    if sys.platform == "linux":
        quota = _read("/sys/fs/cgroup/cpu.max").split()
        if not quota:
            quota = [_read(f"/sys/fs/cgroup/cpu/cpu.cfs_{key}_us") for key in ("quota", "period")]
        if len(quota) == 2 and all(v.isdigit() and int(v) > 0 for v in quota):
            count = min(count, max(1, int(quota[0]) // int(quota[1])))
    return count


def _available_gib():
    if sys.platform == "win32":
        import ctypes

        # MEMORYSTATUSEX starts with two DWORDs followed by seven DWORD64s.
        status = (ctypes.c_uint64 * 8)()
        status[0] = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status[2] >> 30
    if sys.platform == "linux":
        for line in _read("/proc/meminfo").splitlines():
            if not line.startswith("MemAvailable:"):
                continue
            available = int(line.split()[1]) * 1024
            for limit, usage in (("memory.max", "memory.current"),
                                 ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes")):
                cap, used = (_read("/sys/fs/cgroup/" + name) for name in (limit, usage))
                if cap.isdigit() and used.isdigit():
                    available = min(available, max(0, int(cap) - int(used)))
            return available >> 30
    # Distinguish an unknown limit from less than 1 GiB available.
    return -1


def _gpu_mib():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, timeout=1, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        # Conservative when physical and CUDA-visible ordinals differ.
        return min(int(v) for v in result.stdout.splitlines())
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0


def cpu_formula_workers(threads):
    # Reserve half the CPU for rendering, text recognition and other files.
    if _cores() < max(16, 4 * int(threads)) or _available_gib() < 8:
        return 1
    return 2


def document_schedule(count):
    if count < 2:
        return 1, 1
    from .config_reader import get_device

    cores, ram = _cores(), _available_gib()
    device = get_device().partition(":")[0]
    if device == "auto":
        from rapid_doc.backend.ort_runtime import auto_device
        device = auto_device()
    if device == "cuda":
        free = _gpu_mib() if ram >= 8 else 0
        workers = 4 if cores >= 8 and free >= 12288 else 2 if cores >= 4 and free >= 6144 else 1
    elif device == "cpu":
        workers = 4 if cores >= 20 else 2 if cores >= 4 else 1
    else:
        return 1, 1
    two_worker_gib = 6 if device == "cpu" else 8
    workers = min(workers, 4 if ram >= 16 else 2 if ram >= two_worker_gib else 1)
    return min(count, workers), min(count, workers * (4 if ram >= 16 else 2))
