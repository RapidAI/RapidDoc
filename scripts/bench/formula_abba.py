"""Compare FormulaNet CPU threads or an alternative model on ordered image crops."""

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
from PIL import Image

from rapid_doc.model.formula.rapid_formula_self.model_handler.pp_formulanet_plus.pre_process import (
    PPPreProcess,
)


def run(path, threads, inputs):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    outputs = []
    seconds = 0.0
    for index, image in enumerate(inputs):
        start = perf_counter()
        result = session.run(None, {name: image})[0]
        if index:
            seconds += perf_counter() - start
        outputs.append(result)
    return outputs, seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("images", type=Path, nargs="+", help="First crop is warmup")
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--threads", type=int, nargs=2, default=[0, 8])
    args = parser.parse_args()
    if len(args.images) < 2 or min(args.threads) < 0:
        parser.error("supply at least two crops and nonnegative thread counts")
    prepare = PPPreProcess((384, 384))
    inputs = []
    for path in args.images:
        with Image.open(path) as image:
            inputs.append(prepare([np.asarray(image.convert("RGB"))])[0])
    reference = None
    different = False
    for slot in (0, 1, 1, 0):
        path = args.candidate if slot and args.candidate else args.model
        threads = args.threads[slot]
        result, seconds = run(path, threads, inputs)
        if reference is None:
            reference = result
        changed = [p.name for p, a, b in zip(args.images, reference, result)
                   if not np.array_equal(a, b)]
        different |= bool(changed)
        print(json.dumps(dict(model=path.name, ort=ort.__version__, threads=threads,
                              seconds=seconds, token_mismatches=changed)), flush=True)
        gc.collect()
    if different:
        raise SystemExit("Token mismatch")


if __name__ == "__main__":
    main()
