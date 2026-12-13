"""Time FormulaNet and collect ORT node events separately from latency runs."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import onnxruntime as ort


def load_inputs(path):
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    from PIL import Image
    from rapid_doc.model.formula.rapid_formula_self.model_handler.pp_formulanet_plus.pre_process import (
        PPPreProcess,
    )
    prepare = PPPreProcess((384, 384))
    batches = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            with Image.open(path.parent / line.strip()) as image:
                batches.append(prepare([np.asarray(image.convert("RGB"))])[0])
    return batches


def summarize(path):
    events = json.loads(Path(path).read_text(encoding="utf-8"))
    totals = Counter()
    nodes = Counter()
    for event in events:
        if event.get("cat") != "Node" or not event["name"].endswith("_kernel_time"):
            continue
        args = event["args"]
        op = args.get("op_name")
        if not op or op in ("Loop", "If", "Scan"):
            continue
        key = f"{args.get('provider', '?')}/{op}"
        totals[key] += event["dur"]
        nodes[key + "/" + event["name"]] += event["dur"]
    return {"ops_us": dict(totals.most_common(12)), "nodes_us": dict(nodes.most_common(8))}


def session(model, device, threads, prefix):
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if prefix:
        opts.enable_profiling = True
        opts.profile_file_prefix = str(prefix)
    if device == "webgpu":
        from rapid_doc.backend.ort_runtime import create_gpu_session
        return create_gpu_session(model, opts, device)
    ep = "CPUExecutionProvider" if device == "cpu" else "CUDAExecutionProvider"
    engine = ort.InferenceSession(model, opts, providers=[ep])
    if ep not in engine.get_providers():
        raise RuntimeError(f"Missing {ep}")
    return engine


def run(args, images, directory=None, move=False):
    models = [(args.model, args.device)]
    if args.device == "webgpu":
        from rapid_doc.model.formula.rapid_formula_self.inference_engine.onnxruntime.partition import (
            partition_formula,
        )
        encoder, decoder = partition_formula(args.model)
        models = [(encoder, "webgpu"), (decoder, "cpu")]
    if move:
        import onnx
        from scripts.bench.formula_invariant import SOURCE, hoist
        if hashlib.sha256(args.model.read_bytes()).hexdigest() != SOURCE:
            raise ValueError("Unexpected source model")
        data, device = models[-1]
        model = onnx.load_from_string(data) if isinstance(data, bytes) else onnx.load(data)
        models[-1] = (hoist(model).SerializeToString(), device)
        del model, data
    engines = [
        session(m, device, args.threads, directory / str(i) if directory else None)
        for i, (m, device) in enumerate(models)
    ]
    rows = []
    for image in images:
        value = image
        times = []
        for engine in engines:
            name = engine.get_inputs()[0].name
            start = perf_counter()
            value = engine.run(None, {name: value})[0]
            times.append(round((perf_counter() - start) * 1000, 3))
        rows.append(dict(tokens=value.size, sha256=hashlib.sha256(value.tobytes()).hexdigest(),
                         stage_ms=times))
    profiles = [summarize(s.end_profiling()) for s in engines] if directory else []
    return rows, profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "cuda", "webgpu"))
    parser.add_argument("model", type=Path)
    parser.add_argument("inputs", type=Path, help="NPY batches or a text list of crop paths, first is warmup")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare-hoist", action="store_true", help="ABBA test the invariant projection")
    args = parser.parse_args()
    images = load_inputs(args.inputs)
    if len(images) < 2 or args.threads < 1:
        parser.error("Need at least two inputs and a positive thread count")
    if args.compare_hoist:
        trials = []
        for move in (False, True, True, False):
            rows, _ = run(args, images, move=move)
            ms = sum(sum(row["stage_ms"]) for row in rows[1:])
            trials.append(dict(hoisted=move, rows=rows, warm_ms=ms))
            print(move, round(ms, 2), flush=True)
        args.output.write_text(json.dumps(trials, indent=2), encoding="utf-8")
        if len({tuple(r["sha256"] for r in t["rows"]) for t in trials}) != 1:
            raise SystemExit("Token mismatch")
        return
    rows, _ = run(args, images)
    with tempfile.TemporaryDirectory() as tmp:
        traced, profiles = run(args, images[:2], Path(tmp))
    if [p["sha256"] for p in traced] != [p["sha256"] for p in rows[:2]]:
        raise RuntimeError("Profiling changed model output")
    result = dict(device=args.device, ort=ort.__version__, threads=args.threads, rows=rows,
                  profiles=profiles)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
