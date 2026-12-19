from io import BytesIO
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest
from rapidocr.ch_ppocr_det.utils import DetPreProcess
from reportlab.pdfgen.canvas import Canvas

from rapid_doc.cli.common import convert_pdf_bytes_to_bytes_by_pypdfium2
from rapid_doc.model.ocr.ocr_patch import _LookupDetPreProcess
from rapid_doc.utils import model_utils
from rapid_doc.utils.cut_image import cut_image_batch


@pytest.mark.parametrize("mean", [None, [0.485, 0.456, 0.406]])
def test_all_detector_byte_values(mean):
    data = np.arange(256, dtype=np.uint8).reshape(16, 16)
    image = np.stack([data, data.T, 255 - data], axis=-1)
    kwargs = dict(mean=mean, std=[0.229, 0.224, 0.225])
    expected = DetPreProcess(**kwargs).normalize(image).astype(np.float32)
    np.testing.assert_array_equal(_LookupDetPreProcess(**kwargs).normalize(image), expected)


def test_pdf_whole_and_subset_preserve_mapping():
    out = BytesIO()
    canvas = Canvas(out)
    for text in ["one", "two"]:
        canvas.drawString(10, 10, text)
        canvas.showPage()
    canvas.save()
    pdf = out.getvalue()
    source = {"pdf_bytes": pdf, "page_strategies": ("ocr", "text")}
    assert convert_pdf_bytes_to_bytes_by_pypdfium2(source)["pdf_bytes"] is pdf
    sliced = convert_pdf_bytes_to_bytes_by_pypdfium2(source, 1, 1)
    assert sliced["page_strategies"] == ("text",)
    assert sliced["pdf_bytes"] != pdf


def test_cleanup_interval_and_low_vram(monkeypatch):
    clean = Mock()
    monkeypatch.delenv("MINERU_DONOT_CLEAN_MEM", raising=False)
    monkeypatch.setattr(model_utils, "clean_memory", clean)
    monkeypatch.setattr(model_utils, "_pages_since_cleanup", 0)
    monkeypatch.setattr(model_utils, "get_vram", lambda _: 24)
    model_utils.clean_batch_memory("cuda", 15)
    clean.assert_not_called()
    model_utils.clean_batch_memory("cuda", 1)
    clean.assert_called_once_with("cuda")
    monkeypatch.setattr(model_utils, "get_vram", lambda _: 8)
    model_utils.clean_batch_memory("cuda", 1)
    assert clean.call_count == 2


def test_crop_bytes_and_write_order():
    page = Image.new("RGB", (40, 40), "blue")
    spans = [{"type": "table", "bbox": [i, i, i + 10, i + 12]} for i in range(5)]
    serial, parallel = Mock(), Mock()
    for span in spans:
        cut_image_batch([span], [], False, 0.9, page, "digest", 0, serial, 1)
    cut_image_batch(spans, [], False, 0.9, page, "digest", 0, parallel, 1)
    assert parallel.write.call_count == len(spans)
    assert parallel.write.call_args_list == serial.write.call_args_list
