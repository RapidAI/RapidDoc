from contextlib import closing
from io import BytesIO
from pathlib import Path

import pypdfium2
import pytest
from PIL import Image, ImageCms, ImageDraw
from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader

from rapid_doc import prepare_image_pdf, prepare_long_page_pdf
from rapid_doc.pdf_pagination import PaginationLimitError


def _pdf(*, size=(240, 1200), mixed=False, form_text=False):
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
        if form_text:
            pdf.saveState()
            pdf.translate(20, y)
            pdf.beginForm(f"row{index}")
            pdf.drawString(0, 0, f"Source row {index}")
            pdf.endForm()
            pdf.doForm(f"row{index}")
            pdf.restoreState()
        else:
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


def test_vector_slices_keep_each_table_panel_and_all_rows():
    data = (Path(__file__).parent / "fixtures" / "long-table-panels.pdf").read_bytes()
    result = prepare_long_page_pdf(data)
    assert result.prepared
    rows = []
    for mapping, page in zip(result.page_mappings, PdfReader(BytesIO(result.pdf_bytes)).pages, strict=True):
        assert mapping.strategy == "vector_split"
        top, bottom = mapping.source_y_range_pt
        assert all(min(y % 240, 240 - y % 240) < 18 for y in (top, bottom))
        lines = page.extract_text().splitlines()
        assert lines and len(lines) % 8 == 0
        rows.extend(lines)
    assert rows == [f"Row {i:02d}" for i in range(48)]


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


def test_vector_pagination_preserves_nested_marks_on_their_visible_slices():
    with BytesIO() as output:
        pdf = Canvas(output, pagesize=(240, 1200))
        pdf.addLiteral("/P << /MCID 7 /Lang (en-US) >> BDC")
        pdf.addLiteral("/Artifact << /Type /Pagination /Subtype /Header /Attached [/Top] >> BDC")
        pdf.drawString(20, 1160, "Header")
        pdf.addLiteral("EMC")
        pdf.addLiteral("BT /F1 12 Tf 1 0 0 1 20 820 Tm /P BMC (Middle) Tj EMC ET")
        pdf.drawString(20, 170, "Tail")
        pdf.addLiteral("EMC")
        pdf.save()
        original = output.getvalue()
    result = prepare_long_page_pdf(original)
    assert result.prepared and all(m.strategy == "vector_split" for m in result.page_mappings)
    markers_by_text = {}
    for page in PdfReader(BytesIO(result.pdf_bytes)).pages:
        marks = [
            (op, args[0] if args else None)
            for args, op in page.get_contents().operations if op in (b"BDC", b"BMC", b"EMC")
        ]
        text = page.extract_text().strip()
        if text:
            markers_by_text[text] = marks
        else:
            assert not marks
    assert markers_by_text == {
        "Header": [(b"BDC", "/P"), (b"BDC", "/Artifact"), (b"EMC", None), (b"EMC", None)],
        "Middle": [(b"BDC", "/P"), (b"BMC", "/P"), (b"EMC", None), (b"EMC", None)],
        "Tail": [(b"BDC", "/P"), (b"EMC", None)],
    }


@pytest.mark.parametrize(("before", "after", "reason"), [
    ("/OC /Layer BDC", "EMC", "unsupported_marked_content"),
    ("/P /NamedProperties BDC", "EMC", "unsupported_marked_content"),
    ("/P << /ActualText (replacement) >> BDC", "EMC", "unsupported_marked_content"),
    ("/P BMC", "", "unbalanced_marked_content"),
    ("q /P BMC", "Q q EMC Q", "unbalanced_marked_content"),
    ("", "EMC", "unbalanced_marked_content"),
])
def test_vector_pagination_rejects_unsupported_or_crossed_marks(before, after, reason):
    with BytesIO() as output:
        pdf = Canvas(output, pagesize=(240, 1200))
        pdf.addLiteral(before)
        pdf.drawString(20, 1160, "First line")
        pdf.drawString(20, 170, "Last line")
        pdf.addLiteral(after)
        pdf.save()
        original = output.getvalue()
    result = prepare_long_page_pdf(original)
    assert result.pdf_bytes is original and result.reason == reason


def _long_image():
    image = Image.new("RGB", (180, 900), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    for y in (40, 270, 490, 760):
        draw.rectangle((12, y, 150, y + 60), fill=(42, 93, 147))
    return image


def _stitch_images(pdf_bytes):
    source = PdfReader(BytesIO(pdf_bytes))
    images = [page["/Resources"]["/XObject"]["/image"] for page in source.pages]
    return b"".join(image.get_data() for image in images)


def test_raster_stripes_match_full_render_across_seams(monkeypatch):
    monkeypatch.setattr("rapid_doc._pagination_raster._STRIPE_ROWS", 127)
    original = _pdf()
    dpi = 123
    result = prepare_long_page_pdf(original, native_strategy="raster", raster_dpi=dpi)
    assert result.prepared
    assert len(result.page_mappings) > 2
    assert all(page.strategy == "render_page" and page.fallback_reason is None for page in result.page_mappings)
    with pypdfium2.PdfDocument(original) as source, closing(source[0]) as page:
        with closing(page.render(scale=dpi / 72, draw_annots=False, limit_image_cache=True)) as bitmap:
            with bitmap.to_pil() as expected:
                assert _stitch_images(result.pdf_bytes) == expected.tobytes()


def test_auto_raster_fallback_for_form_text_keeps_mapping_and_links():
    original = _pdf(mixed=True, form_text=True)
    vector = prepare_long_page_pdf(original)
    assert vector.reason == "text_in_form" and vector.pdf_bytes is original
    result = prepare_long_page_pdf(original, native_strategy="auto")
    assert result.prepared and result.omitted_links == 1
    first, *slices = result.page_mappings
    assert first.strategy == "passthrough"
    assert all(item.source_page_index == 1 and item.strategy == "render_page" and item.fallback_reason == "text_in_form"
               for item in slices)
    assert slices[0].source_y_range_pt[0] == 0 and slices[-1].source_y_range_pt[1] == 1200
    assert all(a.source_y_range_pt[1] == b.source_y_range_pt[0] for a, b in zip(slices, slices[1:]))
    reader = PdfReader(BytesIO(result.pdf_bytes))
    assert "Ordinary page" in reader.pages[0].extract_text()
    assert all(not page.extract_text() for page in reader.pages[1:])
    [(index, link)] = [(i, a.get_object()) for i, page in enumerate(reader.pages) for a in page.get("/Annots", [])]
    _, bottom = result.page_mappings[index].source_y_range_pt
    assert link["/A"]["/URI"] == "https://example.org/section"
    assert list(link["/Rect"]) == pytest.approx([19, bottom - 405, 130, bottom - 382])


def test_raster_returns_original_without_a_safe_cut():
    output = BytesIO()
    canvas = Canvas(output, pagesize=(240, 1200))
    canvas.rect(40, 20, 160, 1160, fill=1)
    canvas.save()
    original = output.getvalue()
    result = prepare_long_page_pdf(original, native_strategy="raster")
    assert result.pdf_bytes is original and result.reason == "no_safe_cut"


def test_raster_budget_applies_before_rendering(monkeypatch):
    monkeypatch.setattr("rapid_doc.pdf_pagination.MAX_RASTER_PIXELS", 1_000)
    with pytest.raises(PaginationLimitError, match="raster_pixel_budget"):
        prepare_long_page_pdf(_pdf(), native_strategy="raster")


@pytest.mark.parametrize("method", ["auto", "txt", "ocr"])
def test_prepared_pdf_routes_each_page_through_both_pipeline_stages(monkeypatch, method):
    from rapid_doc import RapidDoc
    from rapid_doc.backend.pipeline import model_json_to_middle_json as middle
    from rapid_doc.backend.pipeline import pipeline_analyze

    short = PdfReader(BytesIO(_pdf(size=(240, 300))))
    long = PdfReader(BytesIO(_pdf()))
    with Image.new("RGB", (240, 300), "#808080") as scan, BytesIO() as scan_pdf, BytesIO() as data:
        scan.save(scan_pdf, format="PDF")
        writer = PdfWriter()
        writer.add_page(short.pages[0])
        writer.add_page(short.pages[0])
        writer.add_page(PdfReader(scan_pdf).pages[0])
        writer.add_page(long.pages[0])
        writer.add_page(short.pages[0])
        writer.write(data)
        prepared = prepare_long_page_pdf(data.getvalue(), native_strategy="raster")
    assert prepared.prepared
    modes = []
    output_modes = []

    def infer(pages, *args):
        modes.append([page[2] for page in pages])
        return [[] for _ in pages]

    def assemble(model, image, page, writer, index, *, ocr_enable, **kwargs):
        output_modes.append((index, ocr_enable))
        return None

    if method != "auto":
        def unexpected_classify(*args, **kwargs):
            pytest.fail("Explicit parsing modes must bypass automatic classification")
        monkeypatch.setattr(pipeline_analyze, "classify", unexpected_classify)
    monkeypatch.setattr(pipeline_analyze, "batch_image_analyze", infer)
    monkeypatch.setattr(middle, "page_model_info_to_page_info", assemble)
    monkeypatch.setattr(middle.AtomModelSingleton, "get_atom_model", lambda *args, **kwargs: None)
    parser = RapidDoc(pdf_pages_batch=2, formula_enable=False, table_enable=False)
    result = parser(prepared, start_page_id=1, parse_method=method)
    expected = [False] + [True] * (len(prepared.page_mappings) - 3) + [False]
    if method != "auto":
        expected = [method == "ocr"] * len(expected)
    assert modes == [expected[i:i + 2] for i in range(0, len(expected), 2)]
    assert output_modes == list(enumerate(expected))
    assert [p["page_idx"] for p in result.middle_json["pdf_info"]] == list(range(len(expected)))


def test_long_png_slices_stitch_back_to_the_original_pixels():
    with _long_image() as image, BytesIO() as encoded:
        image.save(encoded, format="PNG")
        result = prepare_image_pdf(encoded.getvalue(), dpi=144)
        assert result.prepared
        assert result.source_size_px == image.size
        assert result.source_y_ranges_px[0][0] == 0 and result.source_y_ranges_px[-1][1] == image.height
        assert len(result.source_y_ranges_px) > 2
        assert _stitch_images(result.pdf_bytes) == image.tobytes()
        for page, (top, bottom) in zip(PdfReader(BytesIO(result.pdf_bytes)).pages, result.source_y_ranges_px, strict=True):
            assert float(page.mediabox.height) == pytest.approx((bottom - top) / 2)


def test_dense_image_keeps_one_page_with_an_explicit_reason():
    with Image.new("RGB", (100, 600), "black") as image, BytesIO() as data:
        image.save(data, format="PNG")
        result = prepare_image_pdf(data.getvalue())
        assert not result.prepared and result.reason == "no_safe_cut"
        assert result.source_y_ranges_px == ((0, 600),)
        assert _stitch_images(result.pdf_bytes) == image.tobytes()


def test_long_single_image_pdf_keeps_decoded_jpeg_pixels_and_physical_size():
    with _long_image() as image, BytesIO() as encoded:
        image.save(encoded, format="PDF", resolution=144, quality=95)
        original = encoded.getvalue()
    page = PdfReader(BytesIO(original)).pages[0]
    jpeg = page["/Resources"]["/XObject"]["/image"]._data
    with Image.open(BytesIO(jpeg)) as original_image:
        result = prepare_long_page_pdf(original)
        assert result.prepared
        assert _stitch_images(result.pdf_bytes) == original_image.tobytes()
    assert len(result.page_mappings) > 2
    assert all(item.strategy == "extract_image" for item in result.page_mappings)
    assert result.page_mappings[-1].source_y_range_pt[1] == float(page.mediabox.height)
    assert all(float(part.mediabox.width) == 90 for part in PdfReader(BytesIO(result.pdf_bytes)).pages)


def test_dense_single_image_pdf_keeps_the_original_pdf():
    with Image.new("RGB", (100, 600), "black") as image, BytesIO() as data:
        image.save(data, format="PDF")
        original = data.getvalue()
    result = prepare_long_page_pdf(original)
    assert not result.prepared and result.reason == "no_safe_cut"
    assert result.pdf_bytes is original


def test_reportlab_wrapper_preserves_flate_pixels():
    with _long_image() as image, BytesIO() as data:
        canvas = Canvas(data, pagesize=image.size)
        canvas.drawImage(ImageReader(image), 0, 0, *image.size)
        canvas.save()
        result = prepare_long_page_pdf(data.getvalue())
        assert result.prepared
        assert all(item.strategy == "extract_image" for item in result.page_mappings)
        assert _stitch_images(result.pdf_bytes) == image.tobytes()


def test_image_output_preserves_rgb_icc_profile():
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    with _long_image() as image, BytesIO() as data:
        image.save(data, format="PNG", icc_profile=profile)
        result = prepare_image_pdf(data.getvalue())
        reader = PdfReader(BytesIO(result.pdf_bytes))
        for page in reader.pages:
            color = page["/Resources"]["/XObject"]["/image"]["/ColorSpace"]
            assert color[0] == "/ICCBased" and color[1].get_object().get_data() == profile


def test_broken_xref_preserves_pdfium_readable_source():
    import re

    data = re.sub(rb"startxref\s+(\d+)", lambda m: b"startxref\n" + str(int(m[1]) + 1).encode(), _pdf())
    result = prepare_long_page_pdf(data)
    assert result.pdf_bytes == data
    assert result.reason == "unreadable_pdf_structure"


def test_unreadable_pdf_is_not_silently_accepted():
    from pypdf.errors import PdfReadError

    with pytest.raises(PdfReadError):
        prepare_long_page_pdf(b"%PDF-1.4\ntruncated")


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L"])
def test_banded_png_matches_pillow_pixels_and_cuts(monkeypatch, mode):
    from rapid_doc import _pagination_png as png
    from rapid_doc._pagination_image import normalized_image

    stream = BytesIO()
    with Image.new(mode, (123, 2700), "white") as source:
        draw = ImageDraw.Draw(source)
        for y in range(10, 2690, 37):
            draw.rectangle((0, y, 110, y+22), fill=(40, 5, 70, 123) if mode == "RGBA" else "black")
        source.save(stream, "PNG")
    data = stream.getvalue()
    reference = prepare_image_pdf(data)
    monkeypatch.setattr(png, "_MIN_PIXELS", 1)
    monkeypatch.setattr(png, "_BAND_BYTES", 8192)
    monkeypatch.setattr("rapid_doc.pdf_pagination.normalized_image", lambda _: pytest.fail("full decode"))
    result = prepare_image_pdf(data)
    assert result.source_y_ranges_px == reference.source_y_ranges_px
    image, _ = normalized_image(data)
    with image:
        assert _stitch_images(result.pdf_bytes) == image.tobytes()
    with pytest.raises(ValueError, match="checksum"):
        prepare_image_pdf(data[:-1] + bytes([data[-1] ^ 1]))


def test_large_multichunk_png_streams_across_idat_and_band_edges(monkeypatch):
    import numpy as np

    pixels = np.random.default_rng(204).integers(0, 256, (4096, 1024, 3), dtype=np.uint8)
    pixels[1400:1410] = 255
    pixels[2800:2810] = 255
    stream = BytesIO()
    with Image.fromarray(pixels) as image:
        image.save(stream, "PNG", compress_level=1)
    monkeypatch.setattr("rapid_doc.pdf_pagination.normalized_image", lambda _: pytest.fail("full decode"))
    result = prepare_image_pdf(stream.getvalue())
    assert len(result.source_y_ranges_px) == 3
    assert _stitch_images(result.pdf_bytes) == pixels.tobytes()
