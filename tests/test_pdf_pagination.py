from io import BytesIO

import pytest
from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen.canvas import Canvas

from rapid_doc import prepare_long_page_pdf
from rapid_doc.pdf_pagination import PaginationLimitError


def _pdf(*, size=(240, 1200), mixed=False):
    stream = BytesIO()
    pdf = Canvas(stream, pagesize=size)
    if mixed:
        pdf.setPageSize((240, 300))
        pdf.drawString(20, 240, "Ordinary page")
        pdf.showPage()
        pdf.setPageSize(size)
    for index, y in enumerate((size[1] - 40, size[1] - 390, size[1] - 720), start=1):
        if y <= 0:
            break
        pdf.drawString(20, y, f"Source row {index}")
        pdf.rect(20, y - 45, 100, 12, stroke=1)
    if size[1] > 600:
        pdf.linkURL("https://example.org/section", (19, size[1] - 405, 130, size[1] - 382), thickness=0)
        pdf.linkURL("javascript:void(0)", (19, size[1] - 735, 130, size[1] - 712), thickness=0)
    pdf.save()
    return stream.getvalue()


def test_preserves_text_vector_content_and_external_link_in_mixed_pdf():
    original = _pdf(mixed=True)
    result = prepare_long_page_pdf(original)
    assert result.prepared and result.omitted_links == 1
    reader = PdfReader(BytesIO(result.pdf_bytes))
    first, *slices = result.page_mappings
    assert first.strategy == "passthrough" and first.source_y_range_pt == (0., 300.)
    assert [item.source_page_index for item in slices] == [1] * len(slices)
    assert slices[0].source_y_range_pt[0] == 0 and slices[-1].source_y_range_pt[1] == 1200
    assert all(a.source_y_range_pt[1] == b.source_y_range_pt[0] for a, b in zip(slices, slices[1:]))
    assert len(reader.pages) == len(result.page_mappings) > 2
    texts = " ".join(page.extract_text() for page in reader.pages)
    assert all(texts.count(f"Source row {n}") == 1 for n in (1, 2, 3))
    assert "Ordinary page" in reader.pages[0].extract_text()
    assert any(op == b"re" and args[-2:] == [100, 12]
               for page in reader.pages for args, op in page.get_contents().operations)
    for page in reader.pages:
        assert float(page.mediabox.width) == 240
    [link] = [(i, a.get_object()) for i, page in enumerate(reader.pages) for a in page.get("/Annots", [])]
    index, annotation = link
    _, bottom = result.page_mappings[index].source_y_range_pt
    assert annotation["/A"]["/URI"] == "https://example.org/section"
    assert list(annotation["/Rect"]) == pytest.approx([19, bottom - 405, 130, bottom - 382])


def test_normal_pdf_is_returned_byte_for_byte():
    original = _pdf(size=(240, 300))
    result = prepare_long_page_pdf(original)
    assert result.pdf_bytes is original and result.reason == "not_long"
    assert result.page_mappings[0].strategy == "passthrough"


def test_document_with_bookmarks_keeps_the_original():
    writer = PdfWriter(clone_from=BytesIO(_pdf()))
    writer.add_outline_item("Original outline", 0)
    with BytesIO() as output:
        writer.write(output)
        data = output.getvalue()
    result = prepare_long_page_pdf(data)
    assert result.pdf_bytes is data and result.reason == "unsupported_document_structure"


def test_output_page_budget():
    with pytest.raises(PaginationLimitError, match="output_page_budget"):
        prepare_long_page_pdf(_pdf(mixed=True), max_pages=2)


def test_does_not_cut_through_a_tall_local_vector_object():
    output = BytesIO()
    canvas = Canvas(output, pagesize=(240, 1200))
    canvas.rect(40, 20, 160, 1160, fill=1)
    canvas.save()
    data = output.getvalue()
    result = prepare_long_page_pdf(data)
    assert result.pdf_bytes is data and result.reason == "no_safe_cut"
