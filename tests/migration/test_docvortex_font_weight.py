"""Verify embedded font weights through both native PDF pipelines."""

from io import BytesIO
from pathlib import Path

from pypdf import PdfWriter
from pypdf.generic import NameObject, NumberObject
import pytest
from rapid_doc_rust import analyze_native_pdf, read_pdf_character_primitives
import reportlab
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from rapid_doc._vendor.docvortex_core.document.pdf import PDFDocument
from rapid_doc.model.docvortex_adapter import analyze_docvortex_layout


def _font_pdf(*, explicit_weight=None, embedded=True):
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(500, 300))
    text = canvas.beginText(40, 240)
    fonts = Path(reportlab.__file__).parent / "fonts"
    for font, phrase in (("Vera", "Ordinary words "), ("VeraBd", "emphasized words")):
        name = "WeightRegression-" + font
        pdfmetrics.registerFont(TTFont(name, str(fonts / (font + ".ttf"))))
        text.setFont(name, 12)
        text.textOut(phrase)
    canvas.drawText(text)
    canvas.save()

    writer = PdfWriter(clone_from=BytesIO(stream.getvalue()))
    for ref in writer.pages[0]["/Resources"]["/Font"].values():
        font = ref.get_object()
        if "/FontDescriptor" not in font:
            continue
        descriptor = font["/FontDescriptor"]
        # Both faces have identical names and StemV, but different embedded OS/2 weights.
        font[NameObject("/BaseFont")] = descriptor[NameObject("/FontName")] = NameObject("/Opaque")
        descriptor[NameObject("/Flags")] = NumberObject(32)
        descriptor[NameObject("/StemV")] = NumberObject(943)
        if explicit_weight is not None:
            descriptor[NameObject("/FontWeight")] = NumberObject(explicit_weight)
        if not embedded:
            del descriptor["/FontFile2"]
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


@pytest.mark.parametrize(("explicit_weight", "embedded", "expected"), [
    (None, True, (400, 700)),
    (500, True, (500, 500)),
    (None, False, (-1, -1)),
])
def test_embedded_font_weight(explicit_weight, embedded, expected):
    data = _font_pdf(explicit_weight=explicit_weight, embedded=embedded)
    with PDFDocument(data) as doc:
        direct = doc[0].get_chars()
        snapshot = doc[0].get_snapshot().text_geometry.chars
    native = read_pdf_character_primitives(data)["restored_chars"]
    for chars in (direct, snapshot, native):
        weights = {c["char"]: c["font"]["weight"] for c in chars if c["char"] in ("O", "z")}
        assert weights == dict(zip("Oz", expected, strict=True))


def test_native_layout_preserves_inline_bold():
    data = _font_pdf()
    for blocks in (analyze_docvortex_layout(data)[0], analyze_native_pdf(data)["pages"][0]):
        spans = [span for block in blocks for span in block["content"] if isinstance(span, dict)]
        assert "Ordinary words" in "".join(span["content"] for span in spans if "bold" not in span.get("styles", []))
        assert "emphasized words" in "".join(span["content"] for span in spans if "bold" in span.get("styles", []))
