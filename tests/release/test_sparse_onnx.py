import hashlib

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper

from scripts.bench.onnx_sparse_weights import encode, pack, verify


@pytest.mark.parametrize("tail", range(5))
def test_packed_weights_fold_exactly(tail):
    # Exercise padding, both zero signs, subnormals and repeated nonzero values.
    values = np.array([0, 0x80000000, 1, 0xBF800000, 0x7F7FFFFF], dtype="<u4").view("<f4")
    values = np.resize(values, 20000 + tail)
    weight = numpy_helper.from_array(values, "weight")
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, values.shape)
    graph = helper.make_graph(
        [helper.make_node("Identity", ["weight"], ["out"])],
        "sparse_test", [], [output], [weight],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)], ir_version=8)
    assert encode(model.graph) > 0
    onnx.checker.check_model(model)
    original = {"weight": (values.shape, hashlib.sha256(values.tobytes()).digest())}
    assert verify(model, original) == 1
    with pytest.raises(ValueError, match="Weight changed"):
        verify(model, {"weight": (values.shape, bytes(32))})


def test_all_ternary_codes():
    digits = np.arange(243)[:, None] // (3 ** np.arange(5)) % 3
    values = np.array([0., -0., 3.], dtype="<f4")[digits]
    codes, payload = pack(values)
    np.testing.assert_array_equal(codes, np.arange(243))
    assert list(payload[:2].view("<u4")) == [0, 0x80000000]
    assert np.all(payload[2:] == 3.)


def test_small_dense_and_overridable_weights_unchanged():
    graph = helper.make_graph([], "unchanged", [
        helper.make_tensor_value_info("optional", TensorProto.FLOAT, [20000])
    ], [], [
        numpy_helper.from_array(np.ones(20000, dtype=np.float32), "dense"),
        numpy_helper.from_array(np.zeros(20000, dtype=np.float32), "optional"),
        numpy_helper.from_array(np.zeros(12, dtype=np.float32), "small"),
    ])
    original = graph.SerializeToString()
    assert encode(graph) == 0
    assert graph.SerializeToString() == original
