"""RapidFormula-M v1 export contract. Training revisions share the same ABI."""

import mmap

import numpy as np


IDENTITY = {
    "model_name": "RapidFormula-M",
    "architecture": "rapidformula",
    "architecture_version": "1",
}


def set_metadata(model, version="1.0.0"):
    if not compatible_graph(model.graph):
        raise ValueError("Model does not implement the RapidFormula-M v1 tensor layout")
    fields = {**IDENTITY, "model_version": version}
    for index in reversed(range(len(model.metadata_props))):
        if model.metadata_props[index].key in fields:
            del model.metadata_props[index]
    for key, value in fields.items():
        model.metadata_props.add(key=key, value=value)


def compatible_graph(graph):
    boundary = next((i for i, n in enumerate(graph.node) if n.name.startswith("cross_")), None)
    if not boundary or not graph.value_info:
        return False
    before, after = graph.node[boundary - 1], graph.node[boundary]
    if not before.output or not after.input or not (
        before.output[0] == graph.value_info[0].name == after.input[0]
    ):
        return False
    weights = {t.name: t for t in graph.initializer}
    if len(weights) != len(graph.initializer):
        return False
    if sum(k.startswith("step_onnx::MatMul_") for k in weights) != 49:
        return False
    shapes = {
        "table": (7, [15343]),
        "draft_map": (7, [15343]),
        "draft_local": (7, [512]),
        "draft_token.weight": (10, [513, 64]),
        "draft_net.0.weight": (10, [384, 576]),
        "draft_net.2.weight": (10, [2048, 384]),
        "step_decoder_model_decoder_embed_tokens_weight_half": (10, [15343, 512]),
        "step_decoder_model_decoder_embed_positions_weight_half": (10, [2562, 512]),
        "step_onnx::MatMul_715_half": (10, [512, 15343]),
        "cross_onnx::MatMul_266": (1, [2048, 512]),
    }
    for i in range(48):
        dims = {6: [512, 2048], 7: [2048, 512]}.get(i % 8, [512, 512])
        shapes[f"step_onnx::MatMul_{667 + i}_half"] = (10, dims)
    for i in range(267, 279):
        shapes[f"cross_onnx::MatMul_{i}"] = (1, [512, 512])
    for key, (dtype, dims) in shapes.items():
        t = weights.get(key)
        if t is None or t.data_type != dtype or list(t.dims) != dims:
            return False
        if len(t.raw_data) != {7: 8, 10: 2, 1: 4}[dtype] * np.prod(dims):
            return False
    for key, limit in (("draft_map", 513), ("draft_local", 15343)):
        ids = np.frombuffer(weights[key].raw_data, dtype="<i8")
        if ids.min() < 0 or ids.max() >= limit:
            return False
    return True


def is_supported(model):
    fields = [(p.key, p.value) for p in model.metadata_props if p.key in IDENTITY]
    return len(fields) == len(IDENTITY) and dict(fields) == IDENTITY and compatible_graph(model.graph)


def load_supported(path):
    if not path.stat().st_size:
        return None
    # Avoid parsing unrelated FormulaNet exports. Only the protobuf fields decide compatibility.
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if data.find(b"architecture_version") < 0:
            return None
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    return model if is_supported(model) else None
