import subprocess
import sys
from enum import Enum

import numpy as np
import pytest

from rapid_doc.model.ocr.onnx_ops_session import configure_cuda_onnx
from rapid_doc.model.ocr.runtime import EngineType, RapidOCR
from rapid_doc.model.ocr.runtime.ch_ppocr_det.utils import DBPostProcess


def test_no_rapidocr_install_required():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules["rapidocr"] = None
from rapid_doc.model.ocr.rapid_ocr import RapidOcrModel
from rapid_doc.model.ocr.runtime import RapidOCR
assert RapidOCR.__module__.startswith("rapid_doc.")
""",
        ],
        check=True,
    )


@pytest.mark.parametrize(
    "engine,device,expected",
    [
        ("onnxruntime", "cuda", 0),
        ("onnxruntime", "cuda:3", 3),
        ("openvino", "cuda:1", None),
        ("onnxruntime", "cpu", None),
    ],
)
def test_cuda_config(engine, device, expected):
    params = {"Det.engine_type": engine}
    key = "EngineConfig.onnxruntime.cuda_ep_cfg.device_id"
    configure_cuda_onnx(params, device)
    assert params.get(key) == expected
    params[key] = 4
    configure_cuda_onnx(params, device)
    assert params[key] == 4


def test_legacy_enum_values():
    class LegacyEngine(Enum):
        ONNX = "onnxruntime"

    engine = RapidOCR(params={"Det.engine_type": LegacyEngine.ONNX})
    assert engine.cfg.Det.engine_type is EngineType.ONNXRUNTIME


def test_seal_preserves_polygon():
    pred = np.zeros((1, 1, 64, 64), dtype=np.float32)
    pred[..., 10:45, 10:45] = 1
    boxes, scores = DBPostProcess(box_type="poly")(pred, (64, 64))
    assert len(boxes) == len(scores) == 1
    assert len(boxes[0]) > 4


def test_default_ocr_paths(monkeypatch, tmp_path):
    from rapid_doc.model.ocr.runtime import main

    engine = RapidOCR(params={"Global.model_root_dir": tmp_path})
    monkeypatch.setattr(main, "model_path", lambda role, root: root / (role + ".onnx"))
    engine._resolve_model("det", engine.cfg.Det)
    assert engine.cfg.Det.model_path == str(tmp_path / "det.onnx")
    assert engine.cfg.Rec.model_path is None


@pytest.fixture
def embedded_sample(monkeypatch):
    import cv2
    from rapid_doc.model.ocr import rapid_ocr

    monkeypatch.setattr(rapid_ocr, "get_device", lambda: "cpu")
    model = rapid_ocr.RapidOcrModel(ocr_config={"onnx_ops": False})
    image = np.full((140, 580, 3), 255, dtype=np.uint8)
    cv2.putText(
        image, "RapidDoc 123", (18, 92), cv2.FONT_HERSHEY_SIMPLEX, 2.1, (0, 0, 0), 4
    )
    return model.ocr_engine, image


def test_embedded_options_are_call_local(embedded_sample):
    engine, image = embedded_sample
    assert engine(image).txts == ("RapidDoc 123",)
    post = engine.text_det.postprocess_op
    thresholds = post.box_thresh, post.unclip_ratio
    assert not getattr(engine(image, use_rec=False), "txts", None)
    assert engine(image).txts == ("RapidDoc 123",)
    assert not engine(image, text_score=1.1).txts
    engine(image, box_thresh=1.1, unclip_ratio=2.5)
    assert (post.box_thresh, post.unclip_ratio) == thresholds
    assert engine(image).txts == ("RapidDoc 123",)


def test_embedded_word_boxes(embedded_sample):
    engine, image = embedded_sample
    result = engine(image, return_word_box=True, return_single_char_box=True)
    assert result.txts == ("RapidDoc 123",)
    assert "".join(x[0] for x in result.word_results[0]) == result.txts[0]
    for _, confidence, box in result.word_results[0]:
        assert 0 <= confidence <= 1
        assert np.shape(box) == (4, 2)


@pytest.mark.parametrize("key,value", [("lang_type", "en"), ("model_type", "mobile"), ("ocr_version", "PP-OCRv5")])
def test_custom_ocr_requires_path(key, value):
    params = {f"Rec.{key}": value}
    with pytest.raises(ValueError, match="Rec.model_path"):
        RapidOCR(params=params)
    params["Rec.model_path"] = "custom.onnx"
    engine = RapidOCR(params=params)
    engine._resolve_model("rec", engine.cfg.Rec)
    assert engine.cfg.Rec.model_path == "custom.onnx"
