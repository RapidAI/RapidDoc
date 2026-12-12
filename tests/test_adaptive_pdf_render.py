from contextlib import closing
from io import BytesIO
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from rapid_doc.utils.pdf_image_tools import pdf_page_to_image


def test_scan_resolution_and_nested_forms(monkeypatch):
    path = Path(__file__).parent / "fixtures" / "small-page-dpi.pdf"
    with pdfium.PdfDocument(path) as pdf:
        monkeypatch.delenv("RAPIDDOC_PDF_AUTO_UPSCALE", raising=False)
        with closing(pdf[0]) as page, pdf_page_to_image(page)["img_pil"] as image:
            assert image.size == (200, 300)
        monkeypatch.setenv("RAPIDDOC_PDF_AUTO_UPSCALE", "1")
        # Two scans, invisible OCR, scaled Form, vector Form, low-res scan with border.
        for index, dpi in enumerate([240, 320, 200, 240, 320, 200]):
            with closing(pdf[index]) as page, pdf_page_to_image(page)["img_pil"] as image:
                assert image.size == (dpi, dpi * 3 // 2), index


@pytest.mark.parametrize("size,kind,enabled,dpi,expected", [
    ((200, 300), "text", "off", 200, 200),
    ((200, 300), "text", "on", 200, 320),
    ((300, 200), "path", "1", 200, 320),
    ((200, 300), "bitmap", "yes", 200, 200),
    ((200, 300), "empty", "true", 200, 200),
    ((595, 842), "text", "on", 200, 200),
    ((100, 1000), "text", "on", 200, 200),
    ((500, 650), "text", "on", 200, 238.1104),
    ((100, 100), "text", "on", 400, 400),
])
def test_adaptive_model_render(monkeypatch, size, kind, enabled, dpi, expected):
    monkeypatch.setenv("RAPIDDOC_PDF_AUTO_UPSCALE", enabled)
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=size)
    if kind == "text":
        canvas.drawString(15, 30, "A")
    elif kind == "path":
        canvas.rect(20, 20, 50, 50)
    elif kind == "bitmap":
        canvas.drawImage(ImageReader(Image.new("RGB", (20, 30))), 0, 0, *size)
    canvas.showPage()
    canvas.save()
    with pdfium.PdfDocument(stream.getvalue()) as pdf, closing(pdf[0]) as page:
        result = pdf_page_to_image(page, dpi=dpi)
        with result["img_pil"] as image:
            assert result["scale"] == pytest.approx(expected / 72)
            assert max(image.size) <= 3500
