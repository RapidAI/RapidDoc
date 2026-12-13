"""Remove unused hidden channels of two OCRv6 Small detector Conv-GELU-Conv blocks."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


SOURCE = "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e"


def prune(graph):
    weights = {t.name: t for t in graph.initializer}
    for layer in (161, 165):
        i = next(i for i, n in enumerate(graph.node) if f"conv2d_{layer}.w_0" in n.input)
        block = graph.node[i - 6:i + 1]
        first, last = block[0], block[-1]
        if [n.op_type for n in block] != ["Conv", "Div", "Erf", "Add", "Mul", "Mul", "Conv"]:
            raise ValueError("Unexpected detector block")
        hidden = {n.output[0] for n in block[:-1]}
        if any(hidden.intersection(n.input) for j, n in enumerate(graph.node) if not i - 6 <= j <= i):
            raise ValueError("Hidden activations have external consumers")
        # The second convolution ignores these channels regardless of the first bias.
        keep = numpy_helper.to_array(weights[last.input[1]]).any(axis=(0, 2, 3))
        for name, axis in ((first.input[1], 0), (first.input[2], 0), (last.input[1], 1)):
            tensor = weights[name]
            value = np.compress(keep, numpy_helper.to_array(tensor), axis=axis)
            tensor.CopyFrom(numpy_helper.from_array(value, name))
        for v in graph.value_info:
            if v.name in hidden:
                v.type.tensor_type.shape.dim[1].dim_value = int(keep.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.model.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE:
        parser.error("Expected the original OCRv6 Small detector")
    model = onnx.load_from_string(source)
    prune(model.graph)
    onnx.checker.check_model(model, full_check=True)
    data = model.SerializeToString()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(data)
    print(len(data), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
