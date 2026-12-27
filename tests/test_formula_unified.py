"""The single-file adapter must not change normal FormulaNet dispatch."""

from unittest.mock import Mock

import numpy as np
import pytest

from rapid_doc.model.formula.rapid_formula_self.inference_engine.onnxruntime.main import (
    OrtInferSession,
    _is_unified_formula,
)


@pytest.mark.parametrize(
    "unified,token,calls", [(False, 1, 1), (True, 2, 1), (True, 1, 2)]
)
def test_retry_is_limited_to_unfinished_unified_output(unified, token, calls):
    session = OrtInferSession.__new__(OrtInferSession)
    session.unified = unified
    x = np.arange(32 * 32, dtype=np.float32).reshape(1, 1, 32, 32)
    first = [np.array([[0, token]])]
    second = [np.array([[0, 4]])]
    session._infer = Mock(side_effect=[first, second])
    assert session(x) is (first if calls == 1 else second)
    assert session._infer.call_count == calls
    if calls == 2:
        moved = session._infer.call_args.args[0]
        assert moved.shape == x.shape and moved.flags.c_contiguous
        assert moved.dtype == np.float32
        expected = x.reshape(16, 2, 16, 2).mean(axis=(1, 3))
        np.testing.assert_array_equal(moved[0, 0], np.pad(expected, 8, mode="edge"))


def test_filename_does_not_enable_unified_adapter(tmp_path):
    model = tmp_path / "unified.onnx"
    model.write_bytes(b"another model")
    assert not _is_unified_formula(model)


def test_parallel_cpu_crops_keep_order_and_single_image_shape():
    from threading import Barrier

    session = OrtInferSession.__new__(OrtInferSession)
    session.unified = True
    session.cpu_crop_workers = 2
    barrier = Barrier(2)

    def infer(image):
        assert image.shape == (1, 1, 32, 32)
        barrier.wait(timeout=5)
        return [np.array([[0, int(image.flat[0]), 2]])]

    session._infer = infer
    xs = [np.full((1, 1, 32, 32), k, dtype=np.float32) for k in range(4)]
    assert [v.tolist() for v in session.decode_crops(xs)] == [[0, k, 2] for k in range(4)]


def test_pipeline_preserves_order_and_retries_only_truncated_crop():
    session = OrtInferSession.__new__(OrtInferSession)
    session.unified = True
    session.session = Mock()
    session.session.get_providers.return_value = ["CUDAExecutionProvider"]
    session.get_input_names = lambda: ["x"]
    session.session.run.side_effect = lambda _, feed: [feed["x"].copy()]
    session.decoder_session = None
    session.decoder_worker = Mock(
        side_effect=[
            [np.array([[0, k, eos]])] for k, eos in ((3, 2), (4, 1), (5, 2), (6, 2))
        ]
    )
    xs = [np.full((1, 1, 32, 32), k, dtype=np.float32) for k in range(3)]
    result = session.decode_crops(xs)
    assert [v.tolist() for v in result] == [[0, 3, 2], [0, 6, 2], [0, 5, 2]]
    assert session.session.run.call_count == 4
    np.testing.assert_array_equal(session.decoder_worker.call_args.args[0], xs[1])


def test_worker_round_trip_and_shutdown():
    import sys
    import onnx
    from onnx import helper as h
    from rapid_doc.model.formula.rapid_formula_self.inference_engine.onnxruntime.decoder_worker import (
        DecoderWorker,
        DIM,
    )

    graph = h.make_graph(
        [
            h.make_node(
                "Constant",
                [],
                ["out"],
                value=h.make_tensor("tokens", 7, [1, 3], [0, 17, 2]),
            )
        ],
        "test",
        [h.make_tensor_value_info("features", 1, DIM)],
        [h.make_tensor_value_info("out", 7, [1, 3])],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=10)
    onnx.checker.check_model(model)
    worker = DecoderWorker(sys.executable, model.SerializeToString(), 1)
    try:
        for _ in range(2):
            assert worker(np.zeros(DIM, np.float32))[0].tolist() == [[0, 17, 2]]
    finally:
        worker.close()
    assert worker.process.poll() == 0


def test_rapidformula_catalog_matches_python_defaults():
    import json
    from pathlib import Path
    from rapid_doc.model.formula.rapid_formula_self import ModelType, RapidFormulaInput
    from rapid_doc.model.formula.rapid_formula_self.model_handler import ModelProcessor

    catalog = json.loads(
        (Path(__file__).parents[1] / "rust/rapiddoc-inference/models.json").read_text("utf8")
    )
    assert RapidFormulaInput().model_type.value == catalog["defaults"]["formula"] == "rapid_formula_m"
    for model in (ModelType.RAPID_FORMULA_M, ModelType.PP_FORMULANET_PLUS_M):
        entry = catalog["models"][model.value]
        cfg = ModelProcessor.model_map["onnxruntime"][model.value]
        assert cfg["SHA256"] == entry["sha256"]
        assert cfg["model_dir_or_path"] == entry["url"]
        assert entry["filename"] == model.value + ".onnx"
