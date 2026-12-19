from pathlib import Path

import pypdfium2

from rapid_doc.utils.pdf_text_tool import get_page_chars


def test_clip_before_dedup_preserves_partial_glyph_and_ocr():
    # Same page at 0 and 90 degrees. Only A in AB touches the clip.
    with pypdfium2.PdfDocument(Path(__file__).parent / "fixtures/text-clip.pdf") as doc:
        for page in doc:
            chars = get_page_chars(page)["chars"]
            assert "".join(c["char"] for c in chars).split() == ["KEEP", "A", "BODY", "OCR", "ONLY"]
            assert next(c["char_idx"] for c in chars if c["char"] == "A") > 10


def test_visible_table_snapshot_is_separate_from_raw_text():
    from rapid_doc._vendor.docvortex_core.document.pdf import PDFDocument

    with PDFDocument(str(Path(__file__).parent / "fixtures/text-clip.pdf")) as doc:
        for i in range(doc.page_count):
            page = doc[i]
            raw = page.get_snapshot()
            visible = page.get_snapshot(visible_only=True)
            assert page.get_snapshot() is raw
            assert page.get_snapshot(visible_only=True) is visible
            assert raw is not visible
            assert "HIDDEN" in "".join(c["char"] for c in raw.text_geometry.chars)
            for chars in (visible.text_geometry.chars, page.get_chars(visible_only=True),
                          page.get_chars_with_geometry(visible_only=True).chars):
                assert "".join(c["char"] for c in chars).split() == ["KEEP", "A", "BODY"]


def test_table_visibility_respects_paint_order_and_partial_coverage():
    from io import BytesIO

    from reportlab.pdfgen.canvas import Canvas

    from rapid_doc._vendor.docvortex_core.document.pdf import PDFDocument

    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(240, 160))
    canvas.drawString(10, 120, "BEFORE")
    canvas.drawString(10, 70, "PARTIAL")
    canvas.rect(5, 110, 100, 30, fill=1, stroke=0)
    canvas.rect(5, 60, 12, 30, fill=1, stroke=0)
    canvas.drawString(10, 120, "AFTER")
    canvas.save()
    with PDFDocument(stream.getvalue()) as doc:
        chars = doc[0].get_chars_with_geometry(visible_only=True).chars
        text = "".join(c["char"] for c in chars)
        assert "BEFORE" not in text
        assert "AFTER" in text and "PARTIAL" in text
