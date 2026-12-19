import json
from types import SimpleNamespace

import numpy as np
import pytest

from rapid_doc import ModelResult, RapidOCR
from rapid_doc.model.sdk import _ocr_data


def sample():
    return SimpleNamespace(
        txts=("World", "Hello", "文", "字"),
        scores=(0.9, 0.8, 0.7, 0.6),
        boxes=np.array([[25, 0, 47, 10], [0, 0, 20, 10], [0, 20, 10, 30], [12, 20, 22, 30]]),
        word_results=(("w",), ("h",), ("1",), ("2",)),
        elapse=0.03,
    )


def test_opt_in_order_keeps_line_metadata(monkeypatch):
    from rapid_doc.model.reading_order import xycut_plus

    out = sample()
    monkeypatch.setattr(xycut_plus, "xycut_plus_sort", lambda boxes, **kw: [1, 0, 2, 3])
    default = _ocr_data(out, False, False)
    assert default["text"] == "World\nHello\n文\n字"
    assert default["boxes"] is out.boxes
    sorted_data = _ocr_data(out, True, True)
    assert sorted_data["text"] == "Hello World\n文字"
    assert sorted_data["orders"] == [1, 0, 2, 3]
    assert sorted_data["word_results"][0] == ("h",)
    assert sorted_data["scores"][0] == 0.8
    assert sorted_data["txts"][0] == "Hello"
    assert np.array_equal(sorted_data["boxes"][0], out.boxes[1])
    assert out.txts[0] == "World"
    monkeypatch.setattr(xycut_plus, "xycut_plus_sort", lambda boxes, **kw: [1, 1])
    assert _ocr_data(out, True, False)["text"] == default["text"]


def test_ocr_batch_and_export(monkeypatch, tmp_path):
    from rapid_doc.model.ocr import runtime

    class Stub:
        def __init__(self, **opts):
            pass

        def load_img(self, item):
            return item

        def __call__(self, image):
            return sample()

    monkeypatch.setattr(runtime, "RapidOCR", Stub)
    model = RapidOCR(reading_order=False, merge_fragments=True)
    image = np.full((80, 120, 3), 255, np.uint8)
    ordered_model = RapidOCR()
    default = ordered_model(image)
    assert default.orders == ordered_model(image, reading_order=True).orders
    assert default.orders != ordered_model(image, reading_order=False).orders
    assert default.text == "\n".join(default.txts)
    preview = default.vis()
    assert preview.shape == (80, 240, 3)
    assert np.all(preview[0, 120:] == 255)
    assert model([]) == []
    assert model(image, merge_fragments=False).text.startswith("World\nHello")
    rows = model([image, image])
    assert len(rows) == 2
    assert rows[0].to_text(tmp_path / "result.txt") == "Hello World\n文字"
    data = json.loads(rows[0].to_json(tmp_path / "result.json"))
    assert data["boxes"][0] == [25, 0, 47, 10]
    assert "img" not in data
    assert rows[0].vis(tmp_path / "ocr.png").shape[1] > 120
    assert np.all(image == 255)


@pytest.mark.parametrize(
    "task,data",
    [
        ("seal", dict(boxes=[], txts=[], scores=[], text="")),
        (
            "layout",
            dict(
                boxes=[[4, 3, 80, 40]],
                class_names=["text"],
                scores=[0.9],
                orders=[0],
                polygon_points=[[[4, 3], [80, 3], [80, 40], [4, 40]]],
            ),
        ),
        ("table", dict(cell_bboxes=[[5, 6, 25, 36]], logic_points=[[0, 0, 0, 0]], html="<table/>")),
        ("orientation", dict(angle=90, score=0.95)),
        ("formula", dict(latex=r"\frac{a}{b}")),
    ],
)
def test_result_previews(tmp_path, task, data):
    img = np.full((100, 150, 3), 255, np.uint8)
    result = ModelResult(task, img, data)
    assert json.loads(result.to_json())["task"] == task
    assert isinstance(result.to_text(), str)
    target = tmp_path / "nested" / f"{task}.png"
    assert result.vis(target).ndim == 3
    if task == "table":
        assert result.vis().shape == img.shape
        assert result.vis(mode="logic").shape[1] == 300
        html = result.to_html(tmp_path / "test.html")
        assert "utf-8" in html.lower() and "border" in html
        assert result.to_text(tmp_path / "second.html") == html
    assert target.read_bytes().startswith(b"\x89PNG")
    assert np.all(img == 255)


def test_empty_and_recognition_only():
    from rapid_doc.model.ocr.runtime.utils.output import RapidOCROutput

    assert _ocr_data(RapidOCROutput(), True, True)["text"] == ""
    out = SimpleNamespace(txts=("abc",), elapse=0.0)
    assert _ocr_data(out, True, True)["text"] == "abc"


def test_rgb_models_keep_bgr_preview(monkeypatch, tmp_path):
    from PIL import Image
    from rapid_doc import RapidOrientation
    from rapid_doc.model.orientation import rapid_orientation

    class Engine:
        def __init__(self, **options):
            pass

        def predict_scores(self, rgb):
            assert rgb[0, 0].tolist() == [201, 18, 32]
            return "90", 0.9, 0.8, 0.01

    monkeypatch.setattr(rapid_orientation, "RapidOrientation", Engine)
    pil = Image.new("RGB", (80, 100), (201, 18, 32))
    path = tmp_path / "color.png"
    pil.save(path)
    bgr = np.array(pil)[:, :, ::-1]
    for result in RapidOrientation()([pil, bgr, path, path.read_bytes()]):
        assert np.array_equal(result.img, bgr)
        assert result.vis().shape[:2] == (100, 180)


def test_two_columns_xycut_permutation():
    output = sample()
    output.boxes = np.array([[150, 0, 210, 15], [0, 0, 60, 15], [150, 20, 210, 35], [0, 20, 60, 35]])
    output.txts = ("right1", "left1", "right2", "left2")
    ordered = _ocr_data(output, True, False)
    assert ordered["orders"] == [1, 3, 0, 2]
    assert ordered["text"].splitlines() == ["left1", "left2", "right1", "right2"]
    assert np.array_equal(ordered["boxes"], output.boxes[ordered["orders"]])
