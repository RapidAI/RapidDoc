from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pypdfium2
import pytest
from reportlab.pdfgen.canvas import Canvas

from rapid_doc.backend.pipeline import model_json_to_middle_json as middle
from rapid_doc.utils import pdf_text_tool
from rapid_doc.utils.span_pre_proc import txt_spans_extract


@pytest.mark.parametrize("text,shift,last,expected", [
    ("A B", 0, 2, "A B"), ("A B", 2, 2, "AB"), ("A\nB", 0, 2, "AB"),
    ("中 文", 0, 2, "中文"), ("A B", 0, 3, "AB"),
])
@pytest.mark.parametrize("angle", [90, 270])
def test_vertical_fragment_source_space(text, shift, last, expected, angle):
    boxes = [[0, 0, 6, 8], [0, 9, 0, 9], [shift, 10, shift + 6, 18]]
    if angle == 270:
        boxes.reverse()
    lines = []
    for char, idx, box in zip(text, (0, 1, last), boxes):
        bbox = SimpleNamespace(bbox=box)
        glyph = {"char": char, "char_idx": idx, "bbox": box}
        lines.append({"rotation": np.deg2rad(angle) if idx != 1 else 0, "bbox": bbox,
                      "spans": [{"text": char, "chars": [glyph]}]})
    spans = [{"type": "text", "content": "", "bbox": b}
             for b in [[0, 0, 9, 32], [50, 50, 75, 58], [50, 70, 75, 78]]]
    txt_spans_extract({"blocks": [{"lines": lines}]}, spans, None, 1, [[0, 0, 9, 32, None, None, None, "text"]], [])
    assert spans[0]["content"] == expected


def test_sparse_source_index_survives_pdftext(monkeypatch):
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(240, 300))
    canvas.drawString(10, 180, "ABC DEF")
    canvas.save()
    monkeypatch.setattr(pdf_text_tool.pdfium_c, "FPDFText_HasUnicodeMapError",
                        lambda page, index: int(index in (1, 3)))
    with pypdfium2.PdfDocument(stream.getvalue()) as doc:
        result = pdf_text_tool.get_page(doc[0])
    flagged = [c["char"] for b in result["blocks"] for line in b["lines"]
               for span in line["spans"] for c in span["chars"] if c.get("unicode_map_error")]
    assert flagged == ["B"]


@pytest.mark.parametrize("text,score,expected", [("OK", 0.95, "OK"), ("bad", 0.4, "AB"), ("", 1, "AB")])
def test_only_corrupt_span_uses_ocr(monkeypatch, text, score, expected):
    chars = [{"bbox": [x, 0, x+10, 10], "char_idx": i, "char": c, "unicode_map_error": i == 1}
             for i, (x, c) in enumerate(zip([0, 10, 40, 50], "ABCD"))]
    page = {"blocks": [{"lines": [{"spans": [{"chars": chars}]}]}]}
    spans = [{"type": "text", "bbox": [x, 0, x+20, 10], "content": "", "score": 1} for x in (0, 40)]
    image = np.zeros((10, 60, 3), dtype=np.uint8)
    image[:, ::2] = 255
    txt_spans_extract(page, spans, image, 1, [[0, 0, 60, 10, None, None, None, "text"]], [])
    assert ["np_img" in s for s in spans] == [True, False]
    factory = Mock()
    monkeypatch.setattr(middle, "AtomModelSingleton", factory)
    factory.return_value.get_atom_model.return_value.ocr.return_value = ([(text, score)],)
    block = {"type": "text", "lines": [{"spans": spans}]}
    middle._post_process_ocr({"pdf_info": [{"preproc_blocks": [block], "discarded_blocks": []}]}, "en", {})
    assert [s["content"] for s in spans] == [expected, "CD"]
    assert all("np_img" not in s and "_repair_native" not in s for s in spans)


@pytest.mark.parametrize("mixed", [False, True])
def test_missing_recognizer_preserves_only_optional_repairs(monkeypatch, mixed):
    spans = [{"content": "native", "_repair_native": True, "np_img": "crop", "score": 1}]
    if mixed:
        spans.append({"content": "", "np_img": "required"})
    block = {"type": "text", "lines": [{"spans": spans}]}
    data = {"pdf_info": [{"preproc_blocks": [block], "discarded_blocks": []}]}
    factory = Mock()
    monkeypatch.setattr(middle, "AtomModelSingleton", factory)
    factory.return_value.get_atom_model.side_effect = FileNotFoundError("recognizer")
    if mixed:
        with pytest.raises(FileNotFoundError):
            middle._post_process_ocr(data, "en", {})
    else:
        middle._post_process_ocr(data, "en", {})
        assert spans == [{"content": "native", "score": 1}]
