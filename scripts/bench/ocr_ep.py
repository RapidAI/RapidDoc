"""Run from the repository root with python -m scripts.bench.ocr_ep <provider>."""
import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import onnxruntime as ort

from rapid_doc.backend.ort_runtime import create_gpu_session

MODELS = Path(__file__).resolve().parents[2] / "rapid_doc" / "resources"
PROVIDERS = {
    "cpu": "CPUExecutionProvider",
    "dml": "DmlExecutionProvider",
    "webgpu": "WebGpuExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "cuda-ops": "CUDAExecutionProvider",
}


def session(path, mode, profile_dir=None):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.log_severity_level = 3
    if profile_dir:
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(profile_dir) / "ocr")
    if mode in ("dml", "webgpu"):
        return create_gpu_session(path, options, mode)
    if mode == "cuda-ops":
        from rapid_doc.backend.onnx_ops import create_session

        result = create_session(path, sess_options=options, providers=[PROVIDERS[mode]], fallback=False)
        if not result.optimization_report.enabled:
            raise RuntimeError(result.optimization_report)
        return result
    return ort.InferenceSession(str(path), sess_options=options, providers=[PROVIDERS[mode]])


def benchmark(mode, task, shape):
    path = MODELS / f"PP-OCRv6_{task}_small.onnx"
    inputs = {"x": np.random.default_rng(42).normal(size=shape).astype(np.float32)}
    reference = session(path, "cpu").run(None, inputs)[0]
    # Profile separately so timing excludes tracing overhead.
    with TemporaryDirectory() as directory:
        probe = session(path, mode, directory)
        probe.run(None, inputs)
        events = json.loads(Path(probe.end_profiling()).read_bytes())
        counts = Counter(e["args"]["provider"] for e in events if "provider" in e.get("args", {}))
        del probe
    if not counts[PROVIDERS[mode]]:
        raise RuntimeError(f"No kernels ran on {mode}: {counts}")
    model = session(path, mode)
    if PROVIDERS[mode] not in model.get_providers():
        raise RuntimeError(f"Provider {mode} unavailable")
    timings = []
    for _ in range(15):
        start = perf_counter()
        output = model.run(None, inputs)[0]
        timings.append((perf_counter() - start) * 1000)
    if task == "rec":
        agreement = np.mean(reference.argmax(-1) == output.argmax(-1))
    else:
        agreement = np.mean((reference > 0.3) == (output > 0.3))
    print(task, shape, dict(counts), f"median={np.median(timings[5:]):.2f} ms",
          f"max_abs_error={np.max(np.abs(reference - output)):.6g}", f"agreement={agreement:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=PROVIDERS)
    args = parser.parse_args()
    print("ORT", ort.__version__, args.mode)
    benchmark(args.mode, "rec", (1, 3, 48, 320))
    benchmark(args.mode, "rec", (8, 3, 48, 320))
    benchmark(args.mode, "det", (1, 3, 960, 736))
