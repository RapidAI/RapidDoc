"""Verify the default RapidFormula-M artifact before publication."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path, help="Check a local export instead of ModelScope")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    catalog = json.loads((root / "rust/rapiddoc-inference/models.json").read_text("utf8"))
    model = catalog["models"][catalog["defaults"]["formula"]]
    if model["filename"] != "rapid_formula_m.onnx":
        raise SystemExit("Unexpected default formula model")
    digest = hashlib.sha256()
    size = 0
    print("Checking", args.file or model["url"], flush=True)
    with args.file.open("rb") if args.file else urlopen(model["url"], timeout=60) as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    if digest.hexdigest() != model["sha256"]:
        raise SystemExit(f"RapidFormula-M SHA-256 mismatch ({size} bytes, {digest.hexdigest()})")
    print(f"RapidFormula-M verified ({size} bytes, {digest.hexdigest()})")


if __name__ == "__main__":
    main()
