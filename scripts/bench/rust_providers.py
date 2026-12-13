"""Compare full-page Rust inference across separate processes and warm passes."""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path


def select_trial(scores):
    """Keep the reference unless the median warm time improves by at least 5%."""
    best = min(scores, key=scores.get)
    return best if scores[best] <= 0.95 * scores["default"] else "default"


def tune(args):
    directory = args.tune
    directory.mkdir(parents=True, exist_ok=False)
    baseline = args.baseline
    trials = {"default": []}
    if args.thread_grid:
        for count in args.thread_grid:
            trials[f"threads{count}"] = ["--threads", str(count)]
    elif args.device == "cuda" and not args.threads_only:
        trials.update({f"batch{b}": ["--formula-batch", str(b)] for b in (4, 8)})
    else:
        trials["threads4"] = ["--threads", "4"]
        if not args.threads_only:
            trials["threads4-batch4"] = ["--threads", "4", "--formula-batch", "4"]
    if args.tune_spinning:
        trials.update({f"{name}-spin": [*flags, "--cpu-spinning"]
                       for name, flags in trials.items()})
    scores = {}
    rejected = {}
    for name, flags in trials.items():
        report = directory / f"{name}.json"
        cmd = [
            sys.executable, __file__, args.device, *map(str, args.pdfs),
            "--models", str(args.models), "--output", str(report),
            "--warm-runs", str(args.warm_runs), *flags,
        ]
        if args.compact_dir:
            cmd.extend(["--compact-dir", str(args.compact_dir)])
        if args.detector:
            cmd.extend(["--detector", str(args.detector)])
        if args.check_pdfs:
            cmd.extend(["--check-pdfs", *map(str, args.check_pdfs)])
        if baseline:
            cmd.extend(["--baseline", str(baseline)])
        with (directory / f"{name}.log").open("w", encoding="utf-8") as log:
            status = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        if status:
            if name == "default":
                raise SystemExit(f"Reference failed, see {directory / 'default.log'}")
            rejected[name] = "inference failed"
            if report.is_file():
                rejected[name] = json.loads(report.read_text(encoding="utf-8")).get(
                    "mismatches", "inference failed"
                )
            print(f"Rejected {name}, see {directory / (name + '.log')}", flush=True)
            continue
        if not baseline:
            baseline = report
        runs = json.loads(report.read_text(encoding="utf-8"))["runs"]
        scores[name] = statistics.median(
            sum(p["seconds"] for p in r[:len(args.pdfs)]) for r in runs[1:]
        )
        print(name, round(scores[name], 3), flush=True)
    best = select_trial(scores)
    config = json.loads((directory / f"{best}.json").read_text(encoding="utf-8"))["config"]
    (directory / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    summary = dict(device=args.device, selected=best, median_seconds=scores, rejected=rejected)
    (directory / "selection.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Selected", best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["cpu", "auto", "cuda", "dml", "webgpu"])
    parser.add_argument("pdfs", type=Path, nargs="+")
    parser.add_argument("--check-pdfs", type=Path, nargs="+", default=[],
                        help="Additional regression PDFs excluded from the timing score")
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--compact-dir", type=Path, help="Override only formula and layout weights")
    parser.add_argument("--detector", type=Path, help="Override the OCRv6 Small detector")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--cpu-spinning", action=argparse.BooleanOptionalAction,
                        help="Set busy waiting in ORT CPU thread pools (default off)")
    parser.add_argument("--tune-spinning", action="store_true",
                        help="Also test every preset with busy waiting enabled")
    parser.add_argument("--threads-only", action="store_true",
                        help="Tune CPU thread count while keeping the formula batch at 1")
    parser.add_argument("--thread-grid", type=int, nargs="+",
                        help="With --tune, compare these thread counts against defaults at batch 1")
    parser.add_argument("--formula-batch", type=int)
    parser.add_argument("--export-config", type=Path, help="Save RapidDoc kwargs after matching the baseline")
    parser.add_argument("--baseline", type=Path, help="JSON output of the CPU run")
    parser.add_argument("--warm-runs", type=int, help="Timed passes after the first (default 2 for tuning, 1 otherwise)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--tune", type=Path, help="Benchmark presets in separate processes in a new directory")
    args = parser.parse_args()
    if (args.tune_spinning or args.cpu_spinning is not None) and args.device != "cpu":
        parser.error("CPU spinning options require the cpu device")
    if args.tune_spinning and not args.tune:
        parser.error("--tune-spinning requires --tune")
    if args.cpu_spinning is not None and args.tune:
        parser.error("Use --tune-spinning to compare with the default")
    if args.threads_only and not args.tune:
        parser.error("--threads-only requires --tune")
    if args.thread_grid and (not args.tune or min(args.thread_grid) < 1):
        parser.error("--thread-grid requires --tune and positive thread counts")
    if args.warm_runs is None:
        args.warm_runs = 2 if args.tune else 1
    if args.warm_runs < 1:
        parser.error("--warm-runs must be positive")
    if args.tune:
        if args.export_config or args.threads is not None or args.formula_batch is not None:
            parser.error("--tune manages the configuration and presets")
        if (args.compact_dir or args.detector) and not args.baseline:
            parser.error("Tuning compact weights requires a reference from the original weights")
        if args.tune.exists():
            parser.error("Choose a new directory for tuning")
        return tune(args)
    if args.export_config and (
        not args.baseline or args.export_config.exists()
        or args.export_config.resolve() == args.output.resolve()
    ):
        parser.error("--export-config requires --baseline and a new config path")
    if args.baseline and args.output.resolve() == args.baseline.resolve():
        parser.error("Do not overwrite the reference report")
    all_pdfs = args.pdfs + args.check_pdfs
    reference = None
    if args.baseline:
        reference = json.loads(args.baseline.read_text(encoding="utf-8"))["runs"][0]
        if [p["pdf"] for p in reference] != [pdf.name for pdf in all_pdfs]:
            parser.error("PDF order differs from the reference")
    models = args.models.resolve()
    detector = args.detector.resolve() if args.detector else models / "PP-OCRv6_det_small.onnx"
    if args.detector and not detector.is_file():
        parser.error(f"Missing detector {detector}")
    weights = args.compact_dir.resolve() if args.compact_dir else models
    for name in ("pp_formulanet_plus_m.onnx", "pp_doclayoutv4.onnx"):
        if not (weights / name).is_file():
            parser.error(f"Missing model {weights / name}")
    if any(v is not None and v < 1 for v in (args.threads, args.formula_batch)):
        parser.error("Threads and batch size must be positive")
    options = {"engine_cfg": {"intra_op_num_threads": args.threads}} if args.threads else {}
    batch = {"batch_num": args.formula_batch} if args.formula_batch else {}
    os.environ["RAPID_DOC_DEVICE_MODE"] = args.device
    os.environ["RAPID_MODELS_DIR"] = str(models)
    from rapid_doc_rust import RapidDoc

    table = models / "lynxtsr"
    config = dict(
        parse_method="auto",
        formula_enable=True,
        formula_config={
            **options, **batch,
            "model_dir_or_path": str(weights / "pp_formulanet_plus_m.onnx"),
        },
        layout_config={
            **options,
            "model_type": "pp_doclayoutv4",
            "model_dir_or_path": str(weights / "pp_doclayoutv4.onnx"),
            "docvortex_mode": "off",
        },
        ocr_config={
            **options,
            "Det.model_path": str(detector),
            "Rec.model_path": str(models / "PP-OCRv6_rec_small.onnx"),
        },
        table_config={
            **options,
            "model_type": "lynxtsr",
            "model_dir_or_path": str(table if table.is_dir() else models),
            "lynxtsr_ocr_refine": True,
            "use_rule_table": False,
        },
    )
    # Record the requested arguments before the SDK can normalize nested options.
    if args.cpu_spinning is not None:
        config["cpu_spinning"] = args.cpu_spinning
    config_json = json.dumps(config, indent=2, ensure_ascii=False)
    engine = RapidDoc(**config)
    runs = []
    for _ in range(1 + args.warm_runs):
        pages = []
        for pdf in all_pdfs:
            start = time.perf_counter()
            md = engine(
                pdf, image_dir_name="images", f_dump_middle_json=False, f_dump_content_list=False
            ).markdown
            elapsed = time.perf_counter() - start
            pages.append({
                "pdf": pdf.name,
                "seconds": elapsed,
                "sha256": hashlib.sha256(md.encode("utf-8")).hexdigest(),
            })
        runs.append(pages)
        print(args.device, len(runs), round(sum(p["seconds"] for p in pages[:len(args.pdfs)]), 3))
    report = {
        "requested_device": args.device, "runs": runs,
        "projection_requested": os.getenv("RAPID_DOC_FORMULA_PROJECTION") == "1",
        "timed_count": len(args.pdfs),
        "config": json.loads(config_json),
        "weights": str(weights), "threads": args.threads, "formula_batch": args.formula_batch,
    }
    if reference is None:
        reference = runs[0]
    report["mismatches"] = [
        {"pass": i, "index": j, "pdf": p["pdf"]}
        for i, run in enumerate(runs, 1)
        for j, p in enumerate(run)
        if p["sha256"] != reference[j]["sha256"]
    ]
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if report["mismatches"]:
        raise SystemExit(f"Markdown differs from the reference, see {args.output}")
    if args.export_config:
        with args.export_config.open("x", encoding="utf-8") as stream:
            stream.write(config_json)


if __name__ == "__main__":
    main()
