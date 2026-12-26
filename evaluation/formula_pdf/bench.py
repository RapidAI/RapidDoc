"""Time the formula stage on trusted local caches from collect.py, excluding I/O."""
import argparse
import json
import pickle
import time
from collections import Counter
from pathlib import Path

from rapid_doc.model.formula.rapid_formula_model import RapidFormulaModel


def run(engine, entries, mode, batch):
    results = [("", False, "visual")] * len(entries)
    if mode != "visual":
        results = engine.predict_pdf_entries(entries)
    pending = [j for j, (_, ok, _) in enumerate(results) if not ok]
    if pending and mode != "pdf":
        visual = engine.batch_predict([entries[j]["formula_img"] for j in pending], batch)
        assert len(visual) == len(pending)
        for j, text in zip(pending, visual):
            results[j] = text, False, results[j][2]
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("mode", choices=["visual", "hybrid", "pdf"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--per-source", type=int)
    args = parser.parse_args()
    config = {"model_type": "rapid_formula_pdf"} if args.mode == "pdf" else {"pdf_fastpath": args.mode != "visual"}
    engine = RapidFormulaModel(config)
    worker = getattr(getattr(engine.latex_engine, "session", None), "decoder_worker", None)
    batch = getattr(worker, "default_batch_size", 1)
    print("batch", batch, flush=True)
    seconds = 0
    reasons = Counter()
    with args.out.open("x", encoding="utf8") as out:
        for path in sorted(args.cache.glob("*.pkl")):
            if args.per_source and int(path.stem.split("-")[-1]) >= args.per_source:
                continue
            with path.open("rb") as stream:
                items = pickle.load(stream)
            if not items:
                continue
            if not reasons:
                run(engine, items[:8], args.mode, batch)
                if args.mode == "hybrid":
                    run(engine, items[:4], "visual", batch)
            started = time.perf_counter()
            results = run(engine, items, args.mode, batch)
            duration = time.perf_counter() - started
            seconds += duration
            reasons.update(x[2] for x in results)
            print(path.stem, round(seconds, 3), dict(reasons), flush=True)
            print(json.dumps(dict(key=path.stem, elapsed=duration, predictions=results),
                             ensure_ascii=False), file=out, flush=True)


if __name__ == "__main__":
    main()
