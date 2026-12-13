"""Replay Rust OCR trace crops and compare the full recognition results across builds."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter

from PIL import Image


def read_crops(folder):
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    images = []
    for i, size in enumerate(plan["sizes"]):
        data = (folder / f"crop-{i}.bgr").read_bytes()
        image = Image.frombytes("RGB", tuple(size), data, "raw", "BGR")
        png = io.BytesIO()
        image.save(png, format="PNG", compress_level=1)
        images.append(png.getvalue())
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--device", choices=["cpu", "webgpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if args.runs < 1 or args.threads < 1 or args.output.exists():
        parser.error("Choose positive runs and threads and a new report path")
    if not 1 <= args.batch_size <= 64:
        parser.error("Batch size must be between 1 and 64")
    folders = sorted(
        args.trace.glob("call-*"), key=lambda p: int(p.name.split("-")[-1])
    )
    groups = [crops for path in folders if (crops := read_crops(path))]
    if not groups:
        parser.error("No recognition crops")
    from rapid_doc_rust._diagnostics import OnnxSession

    sha = hashlib.sha256(args.model.read_bytes()).hexdigest()
    engine = OnnxSession(
        args.runtime, args.model, sha, threads=args.threads, device=args.device
    )
    if engine.device != args.device:
        parser.error(f"Requested {args.device}, got {engine.device}")
    trace_hash = hashlib.sha256()
    for crops in groups:
        trace_hash.update(len(crops).to_bytes(8, "little"))
        for crop in crops:
            trace_hash.update(hashlib.sha256(crop).digest())
    expected = None
    if args.baseline:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        if baseline["trace"] != trace_hash.hexdigest() or baseline["model"] != sha:
            parser.error("Trace or model differs from baseline")
        expected = baseline["hashes"]
    report = dict(
        model=sha, device=engine.device, crops=sum(map(len, groups)), seconds=[]
    )
    report.update(
        trace=trace_hash.hexdigest(), threads=args.threads, batch_size=args.batch_size
    )
    for i in range(args.runs + 1):
        start = perf_counter()
        results = [
            engine.recognize_batch_png(crops, batch_size=args.batch_size)
            for crops in groups
        ]
        elapsed = perf_counter() - start
        hashes = [
            hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()
            for group in results
            for item in group
        ]
        if list(map(len, results)) != list(map(len, groups)):
            raise SystemExit("Missing recognition results")
        if expected is None:
            expected = hashes
        if hashes != expected:
            changed = [
                j
                for j, h in enumerate(hashes)
                if j >= len(expected) or expected[j] != h
            ]
            raise SystemExit(
                f"Recognition differs in pass {i}, crop indices {changed[:10]}"
            )
        if i:
            report["seconds"].append(elapsed)
        else:
            report["warmup"] = elapsed
    report["hashes"] = expected
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.device, report["crops"], report["seconds"])


if __name__ == "__main__":
    main()
