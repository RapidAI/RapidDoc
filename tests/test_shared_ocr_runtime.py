import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rapid_doc.model.common import registry
from rapid_doc.model.common.image import resize_ocr_line
from rapid_doc.model.ocr import rapid_ocr
from rapid_doc.model.ocr.runtime import RapidOCR


def test_cache_precedence(monkeypatch, tmp_path):
    monkeypatch.delenv("RAPID_MODELS_DIR", raising=False)
    monkeypatch.delenv("RAPIDDOC_MODEL_DIR", raising=False)
    monkeypatch.setattr(registry.Path, "home", lambda: tmp_path)
    assert registry.model_directory() == tmp_path / ".cache/rapid_doc/models"
    monkeypatch.setenv("RAPIDDOC_MODEL_DIR", str(tmp_path / "alt"))
    assert registry.model_directory() == tmp_path / "alt"
    monkeypatch.setenv("RAPID_MODELS_DIR", str(tmp_path / "shared"))
    assert registry.model_directory() == tmp_path / "shared"
    assert registry.model_directory(tmp_path) == tmp_path


def test_resolve_only_required_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(rapid_ocr, "get_device", lambda: "cpu")
    monkeypatch.setattr(rapid_ocr, "RapidOCR", Mock())
    monkeypatch.setattr(rapid_ocr, "install_onnx_ops", lambda *_: {})
    load = Mock(side_effect=lambda role, directory: directory / (role + ".onnx"))
    monkeypatch.setattr(rapid_ocr, "model_path", load)
    config = {"Global.model_root_dir": tmp_path, "Rec.model_path": "custom.onnx"}
    rapid_ocr.RapidOcrModel(ocr_config=config)
    load.assert_called_once_with("det", tmp_path)
    load.reset_mock()
    rapid_ocr.RapidOcrModel(ocr_config=config, is_seal=True)
    assert [call.args[0] for call in load.call_args_list] == ["seal_det", "rec"]


def test_no_line_classifier_and_word_mapping(monkeypatch):
    engine = RapidOCR()
    assert "Cls" not in engine.cfg and not hasattr(engine, "text_cls")
    assert "cal_rec_boxes" not in vars(engine)
    with pytest.raises(ValueError, match="classification was removed"):
        RapidOCR(params={"Global.use_cls": True})
    model = rapid_ocr.RapidOcrModel.__new__(rapid_ocr.RapidOcrModel)
    model.ocr_engine = engine
    box = [[1, 2], [9, 2], [9, 8], [1, 8]]
    rec = SimpleNamespace(word_results=[[("ab", 0.9, box), ("", 0, None)], []])
    monkeypatch.setattr(engine, "cal_rec_boxes", lambda *_: rec)
    ops = {
        "preprocess": {"ratio_h": 2.5, "ratio_w": 2},
        "padding": {"left": 2, "top": 1},
    }
    assert model.calc_word_boxes([], None, rec, ops, 12, 10) == (
        (("ab", 0.9, [[0, 2], [10, 2], [10, 12], [0, 12]]),),
    )


@pytest.mark.parametrize("shape", [(33, 102, 3), (41, 511, 3), (48, 320, 3)])
def test_shared_line_normalization_exact(shape):
    import cv2
    import math

    img = np.random.default_rng(42).integers(256, size=shape, dtype=np.uint8)
    width = min(320, math.ceil(48 * (shape[1] / float(shape[0]))))
    resized = cv2.resize(img, (width, 48)).astype("float32")
    ref = np.zeros((3, 48, 320), np.float32)
    ref[:, :, :width] = (resized.transpose(2, 0, 1) / 255 - 0.5) / 0.5
    np.testing.assert_array_equal(resize_ocr_line(img, 3, 48, 320), ref)


def test_openvino_ep_registered_once_and_requires_requested_device(monkeypatch):
    from rapid_doc.backend import ort_runtime as runtime

    plugin = Mock()
    plugin.get_ep_name.return_value = "OpenVINOExecutionProvider"
    monkeypatch.setitem(sys.modules, "onnxruntime_ep_openvino", plugin)
    monkeypatch.setattr(runtime, "_openvino_pid", None)
    register = Mock()
    cpu = SimpleNamespace(
        ep_name=plugin.get_ep_name(), device=SimpleNamespace(type="CPU")
    )
    fake = Mock(
        register_execution_provider_library=register,
        OrtHardwareDeviceType=SimpleNamespace(CPU="CPU", GPU="GPU"),
    )
    fake.get_ep_devices.return_value = [cpu]
    fake.InferenceSession.return_value.get_providers.return_value = [cpu.ep_name]
    monkeypatch.setattr(runtime, "ort", fake)
    for _ in range(2):
        options = Mock()
        runtime.create_model_session("x", lambda: options, device="openvino:cpu")
        options.add_provider_for_devices.assert_called_once_with([cpu], {})
    register.assert_called_once()
    with pytest.raises(RuntimeError, match="GPU device unavailable"):
        runtime.create_model_session("x", Mock, device="openvino:gpu")


@pytest.mark.parametrize("device", ["cpu", "cuda", "openvino:cpu", "openvino:npu"])
def test_orientation_only_binds_batch_on_intel_npu(device, tmp_path, monkeypatch):
    from rapid_doc.model.orientation.rapid_orientation import utils

    model = tmp_path / "model.onnx"
    model.touch()
    monkeypatch.setenv("RAPID_DOC_DEVICE_MODE", device)
    opts = Mock()
    monkeypatch.setattr(utils, "session_options", lambda cfg: opts)
    monkeypatch.setattr(
        utils, "create_model_session", lambda path, factory, cfg: factory()
    )
    utils.OrtInferSession({"model_path": model, "use_cuda": False})
    if device == "openvino:npu":
        opts.add_free_dimension_override_by_name.assert_called_once_with(
            "DynamicDimension.0", 1
        )
    else:
        opts.add_free_dimension_override_by_name.assert_not_called()
