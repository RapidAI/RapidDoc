"""Move FormulaNet M's invariant encoder projection outside its decoding Loop."""

import argparse
import hashlib
from pathlib import Path

import onnx

from rapid_doc.backend.formula_projection import SOURCE, hoist

PROJECTED = "f8b269364303217b2925ffee4d0b107cb2cfc620b98a2b6fdecb6eb1539f493a"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = args.model.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE:
        parser.error("Expected original PP-FormulaNet Plus M weights")
    model = onnx.load_from_string(data)
    del data
    candidate = hoist(model).SerializeToString()
    if hashlib.sha256(candidate).hexdigest() != PROJECTED:
        parser.error("Unexpected output digest, check the ONNX serializer version")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(candidate)


if __name__ == "__main__":
    main()
