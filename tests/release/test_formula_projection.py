"""The projection only depends on the encoder feature, never on loop state."""

import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper

from scripts.bench.formula_invariant import hoist


def projection_graph():
    def tensor(name, dtype=TensorProto.FLOAT, dims=(1, 2)):
        return helper.make_tensor_value_info(name, dtype, dims)

    node = helper.make_node
    feature = "p2o.pd_op.transpose.0.0"
    # The five leading nodes stand in for the export's shape computation.
    ops = [node("Identity", ["state"], [f"copy{i}"]) for i in range(5)]
    ops += [
        node("MatMul", [feature, "linear_292.w_0"], ["product"]),
        node("Add", ["product", "linear_292.b_0"], ["Add.21"]),
        node("Identity", ["condition"], ["keep"]),
        node("Add", ["state", "Add.21"], ["next"]),
    ]
    body = helper.make_graph(
        ops, "decoder",
        [tensor("i", TensorProto.INT64, ()), tensor("condition", TensorProto.BOOL, ()),
         tensor("state")],
        [tensor("keep", TensorProto.BOOL, ()), tensor("next")],
        initializer=[
            helper.make_tensor("linear_292.w_0", TensorProto.FLOAT, [2, 2], [1, 2, 3, 4]),
            helper.make_tensor("linear_292.b_0", TensorProto.FLOAT, [2], [5, 6]),
        ],
        value_info=[tensor("product"), tensor("Add.21")],
    )
    graph = helper.make_graph(
        [node("Loop", ["steps", "start", "initial"], ["out"], body=body)], "formula",
        [tensor(feature), tensor("initial")], [tensor("out")],
        initializer=[
            helper.make_tensor("steps", TensorProto.INT64, [], [3]),
            helper.make_tensor("start", TensorProto.BOOL, [], [True]),
        ],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def test_projection_preserves_recurrent_result():
    import numpy as np
    from onnx.reference import ReferenceEvaluator

    model = projection_graph()
    inputs = {"initial": np.ones((1, 2), np.float32),
              "p2o.pd_op.transpose.0.0": np.array([[2, 3]], np.float32)}
    reference = ReferenceEvaluator(model).run(None, inputs)[0]
    result = hoist(model)
    assert [n.op_type for n in result.graph.node] == ["MatMul", "Add", "Loop"]
    assert not result.graph.node[-1].attribute[0].g.initializer
    np.testing.assert_array_equal(ReferenceEvaluator(result).run(None, inputs)[0], reference)


def test_do_not_move_state_dependent_projection():
    model = projection_graph()
    model.graph.node[-1].attribute[0].g.node[5].input[0] = "state"
    with pytest.raises(ValueError, match="Unexpected projection"):
        hoist(model)
