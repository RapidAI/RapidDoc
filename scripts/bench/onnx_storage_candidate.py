"""Make separate, lossy ONNX storage candidates for regression tests.

Only for the single-file RapidDoc ONNX models. Keep inputs, outputs and
operators in their original precision. Never overwrite a model or its cache.
"""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


COMPACT = {
    "pp_formulanet_plus_m": "614b5eb7e13fce8ffc2f9c9f90f00d991488880fe00c208cd474f881daa8d190",
    "pp_doclayoutv4": "33809f49d884041f2e539a57017e6f13e9a9a4ff8cf363bef7ac9876b4f98281",
}
MIXED = {
    "pp_formulanet_plus_m": "9fd7660618a823b826bae364ff0a749019b7098714751b3900ce330e348d3f37",
    "pp_doclayoutv4": "63c6f92dc4e914086471078319f7c79e43d77abf8fe7a8fadc367656d3594f54",
}
PREFIXES = {
    "pp_formulanet_plus_m": ("linear_", "Mul.3", "m_bart_"),
    "pp_doclayoutv4": ("conv2d_",),
}


def narrow(tensor, prefixes=None):
    if prefixes is not None and not tensor.name.startswith(prefixes):
        return False
    if tensor.data_type != TensorProto.FLOAT or len(tensor.raw_data) < 4096:
        return False
    values = np.frombuffer(tensor.raw_data, dtype="<f4")
    if not np.isfinite(values).all() or np.abs(values).max() > 65504:
        return False
    tensor.raw_data = values.astype("<f2").tobytes()
    tensor.data_type = TensorProto.FLOAT16
    return True


def cast(name):
    return helper.make_node("Cast", [name + "__fp16"], [name], to=TensorProto.FLOAT)


def convert(graph, prefixes=None):
    inputs = {item.name for item in graph.input}
    casts = []
    for tensor in graph.initializer:
        if tensor.name not in inputs and narrow(tensor, prefixes):
            casts.append(cast(tensor.name))
            tensor.name += "__fp16"
    # Traverse in reverse so each new Cast stays next to its Constant.
    for i in reversed(range(len(graph.node))):
        node = graph.node[i]
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                convert(attr.g, prefixes)
            elif node.op_type == "Constant" and attr.name == "value" and narrow(attr.t, prefixes):
                name = node.output[0]
                node.output[0] += "__fp16"
                graph.node.insert(i + 1, cast(name))
                break
    for node in reversed(casts):
        graph.node.insert(0, node)


def pack_vocab(body, name, matrix, axis, keep=8192):
    """Keep a vocabulary prefix in FP16, store the rest as per-token INT8."""
    rows = matrix if axis == 0 else matrix.T
    tail = rows[keep:]
    scales = np.maximum(np.abs(tail).max(axis=1, keepdims=True) / 127, 1e-15)
    quantized = np.round(tail / scales).astype(np.int8)

    def store(suffix, values):
        key = name + suffix
        body.initializer.append(numpy_helper.from_array(values if axis == 0 else values.T, key))
        return key

    # Keep constants inside the loop so the encoder/decoder split still has
    # exactly one captured feature. ORT can fold these nodes at session creation.
    q = store("_q", quantized)
    scale = store("_scale", scales)
    high = store("_hi", rows[:keep].astype(np.float16))
    return [
        helper.make_node("Cast", [q], [name + "_float"], to=TensorProto.FLOAT),
        helper.make_node("Mul", [name + "_float", scale], [name + "_tail"]),
        helper.make_node("Cast", [high], [name + "_prefix"], to=TensorProto.FLOAT),
        helper.make_node("Concat", [name + "_prefix", name + "_tail"], [name], axis=axis),
    ]


def convert_formula_vocab(graph):
    body = next(a.g for a in graph.node[-1].attribute if a.name == "body")
    axes = {"Mul.3": 0, "linear_231.w_0": 1}
    weights = {}
    for i in reversed(range(len(body.initializer))):
        tensor = body.initializer[i]
        if tensor.name in axes:
            weights[tensor.name] = numpy_helper.to_array(tensor)
            del body.initializer[i]
    if weights.keys() != axes.keys():
        raise ValueError("Unexpected FormulaNet vocabulary")
    convert(graph)
    nodes = []
    for name, matrix in weights.items():
        nodes.extend(pack_vocab(body, name, matrix, axes[name]))
    for node in reversed(nodes):
        body.node.insert(0, node)


def save_candidate(source, output, prefixes=None, *, formula_vocab=False):
    if formula_vocab:
        catalog = Path(__file__).resolve().parents[2] / "rust/rapiddoc-inference/models.json"
        entry = json.loads(catalog.read_text(encoding="utf-8"))["models"]["pp_formulanet_plus_m"]
        if sha256(source) != entry["sha256"]:
            raise ValueError("Expected original PP-FormulaNet Plus M weights")
    model = onnx.load(source, load_external_data=False)
    if formula_vocab:
        convert_formula_vocab(model.graph)
    else:
        convert(model.graph, prefixes)
    onnx.checker.check_model(model)
    with output.open("xb") as stream:
        onnx.save(model, stream)
    print(source.name, source.stat().st_size, output.stat().st_size)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_pair(source, output, mixed=False):
    catalog = Path(__file__).resolve().parents[2] / "rust/rapiddoc-inference/models.json"
    models = json.loads(catalog.read_text(encoding="utf-8"))["models"]
    manifest = {}
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "compact"
        stage.mkdir()
        for key, expected in (MIXED if mixed else COMPACT).items():
            entry = models[key]
            original = source / entry["filename"]
            candidate = stage / original.name
            if sha256(original) != entry["sha256"]:
                raise ValueError(f"Unexpected original model: {original}")
            save_candidate(original, candidate, PREFIXES[key] if mixed else None)
            if sha256(candidate) != expected:
                raise ValueError(f"Unverified compact graph: {key} (onnx {onnx.__version__})")
            manifest[original.name] = {
                "source_sha256": entry["sha256"], "sha256": expected,
                "source_bytes": original.stat().st_size, "bytes": candidate.stat().st_size,
            }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--formula-vocab", action="store_true", help="FormulaNet M: FP16 with INT8 vocabulary tails")
    mode.add_argument("--pair", action="store_true", help="Build FP16 storage candidates for both models")
    mode.add_argument("--mixed", action="store_true", help="Only narrow selected formula and layout weights")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.pair or args.mixed:
        build_pair(args.source, args.output, mixed=args.mixed)
    else:
        save_candidate(args.source, args.output, formula_vocab=args.formula_vocab)


if __name__ == "__main__":
    main()
