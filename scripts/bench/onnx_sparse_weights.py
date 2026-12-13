"""Store zero-heavy FP32 weights inside a standalone ONNX using standard ops."""

import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


# Only graphs tested with these operators and the SDK's provider rewrites.
MODELS = {
    "f8b269364303217b2925ffee4d0b107cb2cfc620b98a2b6fdecb6eb1539f493a":
        "f45696913d28320fcf00ecad9ba2a6b1ae4fd2395b82300d9e07d2060ca6a714",
    "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e":
        "ee8b0a111a6431ec32d47628b5bafdc8dd434524c7ffb4f5f6c28f3d6fbe433b",
}


def pack(values):
    """Five ternary tags per byte: +zero, -zero, or a stored FP32 value."""
    flat = values.reshape(-1)
    bits = flat.view("<u4")
    tags = np.where(bits & 0x7FFFFFFF, 2, bits >> 31).astype(np.uint8)
    codes = np.pad(tags, (0, -len(tags) % 5)).reshape(-1, 5) @ np.array(
        [1, 3, 9, 27, 81], dtype=np.uint8
    )
    data = np.concatenate((np.array([0., -0.], dtype="<f4"), flat[tags == 2]))
    return codes, data


def encode(graph):
    table = (np.arange(243)[:, None] // (3 ** np.arange(5)) % 3).astype(np.int32)
    tensors = []
    nodes = []
    saved = 0

    def init(name, value):
        tensors.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    lookup = init("__rd_digits", table)
    axis = init("__rd_axis", np.int32(0))
    two = init("__rd_two", np.int32(2))
    one = init("__rd_one", np.int32(1))
    flat = init("__rd_flat", np.array([-1], dtype=np.int64))
    inputs = {i.name for i in graph.input}
    for i in reversed(range(len(graph.initializer))):
        t = graph.initializer[i]
        if t.data_type != TensorProto.FLOAT or len(t.raw_data) < 65536 or t.name in inputs:
            continue
        a = numpy_helper.to_array(t)
        if np.count_nonzero(a) * 10 > a.size * 9:
            continue
        codes, values = pack(a)
        prefix = f"__rd_{i}_"

        def op(kind, suffix, *args, **kwargs):
            name = prefix + suffix
            nodes.append(helper.make_node(kind, args, [name], **kwargs))
            return name

        indices = op("Cast", "codes", init(prefix + "packed", codes), to=TensorProto.INT32)
        digits = op("Gather", "digits", lookup, indices)
        tags = op("Reshape", "tags", digits, flat)
        if a.size % 5:
            tags = op("Slice", "trim", tags, init(prefix + "start", np.array([0], dtype=np.int64)),
                      init(prefix + "end", np.array([a.size], dtype=np.int64)))
        mask = op("Equal", "mask", tags, two)
        count = op("CumSum", "count", op("Cast", "int", mask, to=TensorProto.INT32), axis)
        index = op("Where", "index", mask, op("Add", "offset", count, one), tags)
        weights = op("Gather", "values", init(prefix + "payload", values), index)
        shape = init(prefix + "shape", np.array(a.shape, dtype=np.int64))
        nodes.append(helper.make_node("Reshape", [weights, shape], [t.name]))
        saved += a.nbytes - codes.nbytes - values.nbytes
        del graph.initializer[i]
    if nodes:
        graph.initializer.extend(tensors)
        ordered = list(graph.node)
        del graph.node[:]
        graph.node.extend(nodes)
        graph.node.extend(ordered)
    return saved


def verify(model, originals, temp_dir=None):
    """Run just the constant reconstruction and check its folded ONNX output."""
    import onnxruntime as ort

    weights = {t.name: t for t in model.graph.initializer if t.name.startswith("__rd_")}
    nodes, outputs = [], []
    for node in model.graph.node:
        if not node.input or node.input[0] not in weights:
            break
        nodes.append(node)
        name = node.output[0]
        weights[name] = None
        if name in originals:
            outputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, originals[name][0]))
    remaining = {t.name for t in model.graph.initializer}
    if not outputs or {v.name for v in outputs} != originals.keys() - remaining:
        raise ValueError("Incomplete weight reconstruction graph")
    graph = helper.make_graph(nodes, "check", [], outputs, [v for v in weights.values() if v is not None])
    check = helper.make_model(graph, opset_imports=list(model.opset_import), ir_version=model.ir_version)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    with tempfile.TemporaryDirectory(dir=temp_dir) as tmp:
        opts.optimized_model_filepath = str(Path(tmp) / "folded.onnx")
        session = ort.InferenceSession(check.SerializeToString(), opts, providers=["CPUExecutionProvider"])
        folded = onnx.load(opts.optimized_model_filepath)
        if folded.graph.node:
            raise ValueError("Runtime left reconstruction operations in the inference graph")
        for info, value in zip(outputs, session.run(None, {})):
            shape, digest = originals[info.name]
            if tuple(value.shape) != shape or hashlib.sha256(value.tobytes()).digest() != digest:
                raise ValueError(f"Weight changed: {info.name}")
    return len(outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    source = args.model.read_bytes()
    expected = MODELS.get(hashlib.sha256(source).hexdigest())
    if not expected:
        parser.error("Expected the projected FormulaNet M or original OCRv6 Small detector")
    model = onnx.load_from_string(source)
    del source
    originals = {t.name: (tuple(t.dims), hashlib.sha256(t.raw_data).digest())
                 for t in model.graph.initializer}
    if not encode(model.graph):
        parser.error("No suitable tensors")
    onnx.checker.check_model(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print("Bit-exact folded weights:", verify(model, originals, args.output.parent))
    result = model.SerializeToString()
    if hashlib.sha256(result).hexdigest() != expected:
        parser.error("Unexpected model digest")
    if len(result) >= args.model.stat().st_size:
        parser.error("Not smaller than the original")
    with args.output.open("xb") as f:
        f.write(result)
    print(args.output, len(result), hashlib.sha256(result).hexdigest())


if __name__ == "__main__":
    main()
