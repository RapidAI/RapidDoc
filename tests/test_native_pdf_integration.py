from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from rapid_doc.model.docvortex_adapter import (
    _block_text, analyze_docvortex_layout, convert_docvortex_layout, docvortex_embedded_formula_diagnostics,
    recover_docvortex_table,
)
from rapid_doc.model.layout.rapid_layout import RapidLayoutModel
from rapid_doc.utils.enum_class import CategoryId


def table_pdf():
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(200, 160))
    for x in (20, 70, 120, 170):
        canvas.line(x, 50, x, 140)
    for y in (50, 80, 110, 140):
        canvas.line(20, y, 170, y)
    for r in range(3):
        for c in range(3):
            canvas.drawString(25 + c * 50, 125 - r * 30, f"{r}{c}")
    canvas.save()
    return stream.getvalue()


def test_table_evidence_remains_valid_after_document_close_and_is_reused():
    page = {"_source_pdf_bytes": table_pdf(), "_source_page_index": 0}
    first = recover_docvortex_table(page, (20, 20, 170, 110))
    evidence = page["_docvortex_table_page"]
    # Subsequent regions must use detached evidence, rather than open the source again.
    page["_source_pdf_bytes"] = b"invalid"
    second = recover_docvortex_table(page, (20, 20, 170, 110))
    assert first and second and first.html == second.html
    assert "22" in first.html
    assert page["_docvortex_table_page"] is evidence
    assert "_docvortex_table_page" not in {"_source_pdf_bytes": table_pdf()}


def test_document_native_tables_convert_to_pixel_contract():
    blocks = analyze_docvortex_layout(table_pdf())[0]
    layout = convert_docvortex_layout(blocks, 400, 320)
    tables = [item for item in layout if item["original_label"] == "table"]
    assert tables and "22" in tables[0]["html"]
    assert tables[0]["table_parse_method"] == "docvortex_native"
    assert [item["original_order"] for item in layout] == sorted(item["original_order"] for item in layout)
    for item in layout:
        x0, y0, x1, _, _, y1, *_ = item["poly"]
        assert 0 <= x0 < x1 <= 400 and 0 <= y0 < y1 <= 320


def test_native_academic_abstract_keeps_left_column_before_right_examples():
    pdf = Path(__file__).resolve().parents[1] / "demo" / "pdfs" / "demo3.pdf"
    blocks = analyze_docvortex_layout(pdf.read_bytes())[0]
    texts = [_block_text(block.get("content")) for block in blocks]

    def position(prefix):
        return next(i for i, text in enumerate(texts) if text.startswith(prefix))

    assert position("Understanding tables") == position("Abstract") + 1
    assert position("Understanding tables") < position("1 Introduction") < position("In a nutshell")
    assert position("In a nutshell") < position("Question: Of all song lengths") < position("tables or rows")
    assert sum(block["type"] == "table" for block in blocks) == 2


def test_mixed_document_preserves_pages_and_text_rotation():
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(400, 400))
    for i in range(8):
        canvas.drawString(20, 340 - i * 18, f"Left column row {i}")
        canvas.drawString(230, 340 - i * 18, f"Right column row {i}")
    canvas.saveState()
    canvas.translate(380, 80)
    canvas.rotate(90)
    canvas.drawString(0, 0, "Rotated text")
    canvas.restoreState()
    canvas.showPage()
    canvas.drawImage(ImageReader(Image.new("RGB", (100, 100), "gray")), 0, 0, 400, 400)
    canvas.showPage()
    canvas.drawString(20, 350, "Text after scanned page")
    canvas.save()
    pages = analyze_docvortex_layout(stream.getvalue())
    assert len(pages) == 3
    assert "Left column row" in str(pages[0]) and "Right column row" in str(pages[0])
    assert "Text after scanned page" in str(pages[2])
    rotation = [block for block in pages[0] if block.get("angle")]
    assert rotation and "Rotated text" in str(rotation)
    assert any(item.get("native_text") == "Rotated text" for item in convert_docvortex_layout(rotation, 400, 400))


def test_rule_route_keeps_good_pages_and_falls_back_only_for_missing_layout(monkeypatch):
    monkeypatch.setattr("rapid_doc.model.layout.rapid_layout.get_device", lambda: "cpu")
    model = RapidLayoutModel({"model_type": "pp_doclayoutv2", "docvortex_mode": "rule"})
    assert model.model is None
    fallback = Mock()
    fallback.batch_predict.return_value = [[{"fallback": True}]]
    model._fallback_model = fallback
    images = [np.zeros((160, 200, 3), dtype=np.uint8) for _ in range(2)]
    results = model.batch_predict(images, 2, [
        {"_docvortex_layout": analyze_docvortex_layout(table_pdf())[0]}, {},
    ])
    assert results[0][0]["original_label"] == "table"
    assert results[1] == [{"fallback": True}]
    assert len(fallback.batch_predict.call_args.args[0]) == 1


def test_embedded_formula_diagnostic_is_opt_in_and_keeps_native_layout(monkeypatch):
    monkeypatch.setattr("rapid_doc.model.layout.rapid_layout.get_device", lambda: "cpu")
    info = Mock()
    monkeypatch.setattr("rapid_doc.model.layout.rapid_layout.logger.info", info)
    body = {
        "type": "text", "bbox": [0.1, 0.2, 0.8, 0.5], "content": "A multiline paragraph",
        "lines": [{"bbox": [0.1, y, 0.8, y + 0.02]} for y in (0.22, 0.32, 0.42)],
    }
    equations = [
        {"type": "equation", "bbox": [0.3, y, 0.4, y + 0.03], "content": ""}
        for y in (0.22, 0.32, 0.42)
    ]
    blocks = [body, *equations]
    assert docvortex_embedded_formula_diagnostics(blocks[:-1]) == []
    outside = dict(equations[-1], bbox=[0.3, 0.6, 0.4, 0.63])
    assert docvortex_embedded_formula_diagnostics([body, *equations[:2], outside]) == []

    images = [np.zeros((160, 200, 3), dtype=np.uint8)]
    page = {"_docvortex_layout": blocks, "_source_page_index": 6}
    config = {"model_type": "pp_doclayoutv2", "docvortex_mode": "rule"}
    expected = RapidLayoutModel(config).batch_predict(images, 1, [page])
    info.assert_not_called()
    model = RapidLayoutModel({**config, "docvortex_layout_diagnostics": True})
    assert model.batch_predict(images, 1, [page]) == expected
    assert model._fallback_model is None
    info.assert_called_once()
    assert info.call_args.args[1:4] == (7, 3, 3)
    info.reset_mock()
    model.batch_predict(images, 1, [{**page, "_docvortex_ocr": True}])
    info.assert_not_called()


def test_diagnostic_detects_two_wide_inline_formulas_exported_as_display_blocks():
    body = {
        "type": "text", "bbox": [0.14, 0.47, 0.91, 0.66],
        "lines": [{"bbox": bbox} for bbox in (
            [0.14, 0.55, 0.91, 0.565], [0.394, 0.57, 0.91, 0.585],
            [0.14, 0.59, 0.91, 0.604], [0.14, 0.609, 0.371, 0.623], [0.627, 0.609, 0.91, 0.623],
        )],
    }
    first = {"type": "equation", "bbox": [0.14, 0.567, 0.395, 0.587]}
    second = {"type": "equation", "bbox": [0.376, 0.606, 0.628, 0.626]}
    [finding] = docvortex_embedded_formula_diagnostics([body, first, second])
    assert finding["formula_count"] == 2
    assert docvortex_embedded_formula_diagnostics([body, first]) == []
    detached = {**second, "bbox": [0.42, 0.606, 0.58, 0.626]}
    assert docvortex_embedded_formula_diagnostics([body, first, detached]) == []
    same_row = {**second, "bbox": [0.65, 0.568, 0.9, 0.587]}
    split_line = {**body, "lines": [*body["lines"], {"bbox": [0.395, 0.57, 0.649, 0.585]}]}
    assert docvortex_embedded_formula_diagnostics([split_line, first, same_row]) == []


def test_native_multiline_display_formula_does_not_trigger_prose_diagnostic():
    pdf = Path(__file__).resolve().parents[1] / "demo" / "pdfs" / "demo2.pdf"
    page = analyze_docvortex_layout(pdf.read_bytes())[2]
    equations = [block for block in page if block["type"] == "equation"]

    assert len(equations) == 6
    # The tall piecewise equation (7) stays a single left-column block.
    assert sum(b["bbox"][2] < 0.5 and b["bbox"][3] - b["bbox"][1] > 0.07 for b in equations) == 1
    assert docvortex_embedded_formula_diagnostics(page) == []


def test_rule_plus_s_preserves_table_and_adds_seal(monkeypatch):
    monkeypatch.setattr("rapid_doc.model.layout.rapid_layout.get_device", lambda: "cpu")
    model = RapidLayoutModel({"model_type": "docvortex_rule", "docvortex_mode": "rule_plus_s"})
    supplement = Mock()
    supplement.batch_predict.return_value = [[{
        "category_id": CategoryId.ImageBody, "original_label": "seal", "score": .99,
        "poly": [175, 120, 195, 120, 195, 145, 175, 145],
    }]]
    model._supplement_model = supplement
    results = model.batch_predict([np.zeros((160, 200, 3), dtype=np.uint8)], 1, [
        {"_docvortex_layout": analyze_docvortex_layout(table_pdf())[0]},
    ])
    assert {item["original_label"] for item in results[0]} == {"table", "seal"}


def test_native_code_projection_preserves_indentation_and_blank_rows():
    from rapid_doc._vendor.docvortex_core.analyzers.native.pdf.spatial_text import project_pdf_spatial_text

    lines = ["if x:", "    foo()", "    bar()", "", "done()"]
    chars = [
        {"char": c, "char_idx": y * 20 + x, "bbox": [10 + x*6, y*12, 16 + x*6, y*12 + 10]}
        for y, line in enumerate(lines) for x, c in enumerate(line) if c != " "
    ]
    assert project_pdf_spatial_text(chars, [0, 0, 120, 70], preserve_blank_rows=True) == "\n".join(lines)


def test_optional_native_coverage_requires_pp_improvement(monkeypatch):
    monkeypatch.setattr("rapid_doc.model.layout.rapid_layout.get_device", lambda: "cpu")
    config = {"model_type": "pp_doclayoutv2", "docvortex_mode": "rule"}
    images = [np.zeros((100, 200, 3), dtype=np.uint8)]
    page = {"_docvortex_layout": [{"type": "text", "bbox": [0, 0, 0.5, 1], "content": "A" * 50}],
            "size": (100, 50), "chars": [{"char": "A", "bbox": [i, 5, i+1, 10]} for i in range(100)]}
    baseline = RapidLayoutModel(config).batch_predict(images, 1, [page])
    model = RapidLayoutModel(dict(config, docvortex_min_text_coverage=0.9))
    model._fallback_model = Mock()
    better = [dict(baseline[0][0], poly=[0, 0, 200, 0, 200, 100, 0, 100])]
    model._fallback_model.batch_predict.side_effect = [[[]], [better * 20], [better]]
    assert model.batch_predict(images, 1, [page]) == baseline
    assert model.batch_predict(images, 1, [page]) == baseline
    assert model.batch_predict(images, 1, [page]) == [better]
