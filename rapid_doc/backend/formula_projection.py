"""Move FormulaNet M's invariant encoder projection outside its decoding Loop."""

import hashlib

import onnx


SOURCE = "52afa60ff51ad66cd7840a74188a058fe99081e617d3bd780117a2d67d94f50d"


def hoist(model):
    graph = model.graph
    loop = graph.node[-1]
    if loop.op_type != "Loop":
        raise ValueError("Expected the FormulaNet decoding Loop")
    body = next(a.g for a in loop.attribute if a.name == "body")
    mm, add = body.node[5:7]
    weights = {"linear_292.w_0", "linear_292.b_0"}
    feature = "p2o.pd_op.transpose.0.0"
    if not (
        mm.op_type == "MatMul" and list(mm.input) == [feature, "linear_292.w_0"]
        and add.op_type == "Add" and list(add.input) == [mm.output[0], "linear_292.b_0"]
        and feature not in {v.name for v in body.input}
        and weights <= {t.name for t in body.initializer}
    ):
        raise ValueError("Unexpected projection")
    for src, dst, names in (
        (body.initializer, graph.initializer, weights),
        (body.value_info, graph.value_info, {mm.output[0], add.output[0]}),
    ):
        for i in reversed(range(len(src))):
            if src[i].name in names:
                dst.append(src[i])
                del src[i]
    graph.node.insert(len(graph.node) - 1, mm)
    graph.node.insert(len(graph.node) - 1, add)
    del body.node[5:7]
    onnx.checker.check_model(model)
    return model


def load_original(path):
    """Skip user-supplied and already optimized models."""
    if path.stat().st_size != 593908338:
        return None
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE:
        return None
    return onnx.load_from_string(data)
