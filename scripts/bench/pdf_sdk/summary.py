"""Read native run.py JSONL and flag results requiring a paired retest."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median, quantiles


def read(path):
    samples = defaultdict(list)
    documents = set()
    for line in path.read_text(encoding="utf8").splitlines():
        run = json.loads(line)
        sdk = run["sdk"]
        rows = run["rows"]
        documents.update((run["pdf"], row["sha256"]) for row in rows)
        samples[sdk, "cold_ms"].append(rows[0]["wall_ms"])
        samples[sdk, "warm_ms"].extend(row["ms"] for row in rows[1:])
        samples[sdk, "peak_MiB"].append(run["peak_bytes"] / 2**20)
        samples[sdk, "process_cpu_ms", len(rows)].append(run["cpu_ms"])
    if len(documents) != 1:
        raise ValueError(f"{path}: expected one input and one Markdown digest")
    return documents, samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--before", type=Path)
    args = parser.parse_args()
    documents, samples = read(args.results)
    if args.before:
        original, old = read(args.before)
        if original != documents or old.keys() != samples.keys():
            raise ValueError("Input, output or SDK coverage changed")
    for key, values in sorted(samples.items()):
        if not values:
            raise ValueError(f"Missing samples for {key}")
        center = median(values)
        spread = "-"
        if len(values) > 1:
            q1, _, q3 = quantiles(values, n=4, method="inclusive")
            spread = f"{q3 - q1:.2f}"
        print(*key, f"n={len(values)} median={center:.2f} IQR={spread}", end="")
        if args.before:
            if len(values) != len(old[key]):
                raise ValueError(f"Sample count changed for {key}")
            delta = center / median(old[key]) - 1
            print(f" {delta:+.2%}", "RETEST" if delta >= 0.02 else "", end="")
        print()


if __name__ == "__main__":
    main()
