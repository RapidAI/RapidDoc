"""Run inside the OmniDocBench Linux image, shared by both host launchers."""

import argparse
import multiprocessing as mp
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=("forkserver", "spawn"))
    parser.add_argument("workers", type=int)
    args = parser.parse_args()
    if not 1 <= args.workers <= 128:
        parser.error("match workers must be between 1 and 128")

    mp.set_start_method(args.method)
    if args.method == "forkserver":
        mp.set_forkserver_preload(["src.core.preprocess.text_postprocess", "src.metrics.cal_metric"])
    os.environ.update(OMNIDOCBENCH_CDM_WORKERS="6", OMNIDOCBENCH_TEDS_WORKERS="4",
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    print(f"OmniDocBench start_method={args.method} match_workers={args.workers}", flush=True)
    from src.cli import main as score

    config = Path("configs/custom.yaml")
    config.write_text(f"""end2end_eval:
  metrics:
    text_block:
      metric: [Edit_dist]
    display_formula:
      metric: [Edit_dist, CDM]
    table:
      metric: [TEDS, Edit_dist]
    reading_order:
      metric: [Edit_dist]
  dataset:
    dataset_name: end2end_dataset
    ground_truth:
      data_path: ./gt/OmniDocBench.json
    prediction:
      data_path: ./data_md/predictions
    match_method: quick_match
    match_workers: {args.workers}
    quick_match_truncated_timeout_sec: 300
    timeout_fallback_max_chunk_span: 10
    timeout_fallback_order_penalty: 0.10
""", encoding="utf-8")
    score(["--config", str(config)])


if __name__ == "__main__":
    main()
