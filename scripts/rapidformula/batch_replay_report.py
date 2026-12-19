"""Compare page-level crop replays using exact LaTeX and paired timings."""

import argparse
import csv
import json
from pathlib import Path


def load(path):
    pages = {}
    with path.open(encoding="utf8") as src:
        for line in src:
            page = json.loads(line)
            if page["page"] in pages:
                raise ValueError(f"Duplicate page in {path}: {page['page']}")
            pages[page["page"]] = page
    return pages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    reference = load(args.reference)
    total = sum(len(p["rows"]) for p in reference.values())
    if not total:
        raise ValueError("No reference crops")
    base = sum(p["sec"] for p in reference.values())
    failures = 0
    with args.csv.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["run", "page", "crops", "reference_s", "elapsed_s", "different_ids"])
        for path in args.candidates:
            pages = load(path)
            if pages.keys() != reference.keys():
                raise ValueError(f"Different page set in {path}")
            mismatches = 0
            elapsed = 0
            for name, expected in reference.items():
                page = pages[name]
                ref, actual = expected["rows"], page["rows"]
                if ref.keys() != actual.keys():
                    raise ValueError(f"Different crop IDs in {path}: {name}")
                bad = [key for key in ref if ref[key] != actual[key]]
                elapsed += page["sec"]
                mismatches += len(bad)
                writer.writerow([path.stem, name, len(ref), expected["sec"], page["sec"], " ".join(bad)])
            print(f"{path.stem}: {elapsed:.3f}s, {elapsed * 1000 / total:.3f} ms/crop, "
                  f"{base / elapsed:.3f}x, {mismatches}/{total} mismatches")
            failures += mismatches
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
