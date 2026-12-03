# Native protection adapted from DocVortex c5aa46c (MIT).
"""Opt-in vector pagination for PDFs with unusually tall pages."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from io import BytesIO
import math
from statistics import median
from typing import Literal

from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, DictionaryObject, FloatObject, NameObject, NumberObject, TextStringObject

from ._pagination_image import extract_full_page_image, image_color_space, normalized_image, occupied_rows, write_image_page
from ._vendor.docvortex_core.document.pdf import PDFDocument
from ._vendor.docvortex_core.document.pdf.long_page_vector import (
    PaginationLimitError, VectorUnsupported, _geometry, build_slices, check_resources,
    clone_resources, copy_metadata, verify_slices,
)

_MAX_BYTES = 256 * 1024 * 1024
_MAX_ITEMS = 100_000
_EXTERNAL_SCHEMES = {"http", "https", "mailto", "tel"}


@dataclass(frozen=True)
class PagePaginationMapping:
    """Zero-based page indices and a top-down interval in original visible-page points."""

    output_page_index: int
    source_page_index: int
    source_y_range_pt: tuple[float, float]
    strategy: Literal["passthrough", "vector_split", "extract_image"]


@dataclass(frozen=True)
class PreparedLongPagePdf:
    pdf_bytes: bytes
    page_mappings: tuple[PagePaginationMapping, ...] = ()
    reason: str | None = None
    omitted_links: int = 0

    @property
    def prepared(self) -> bool:
        return self.reason is None


@dataclass(frozen=True)
class PreparedImagePdf:
    """A PDF containing exact normalized RGB slices and their half-open source row intervals."""

    pdf_bytes: bytes
    source_size_px: tuple[int, int]
    source_y_ranges_px: tuple[tuple[int, int], ...]
    reason: str | None = None

    @property
    def prepared(self) -> bool:
        return self.reason is None


def _source_links(page):
    """Read appearance-free URI links and convert their rectangles to top-down coordinates."""
    matrix, (_, height) = _geometry(page)
    a, b, c, d, e, f = matrix
    links = []
    omitted = 0
    for reference in page.get("/Annots", ()):
        annot = reference.get_object()
        action = annot["/A"] if "/A" in annot else None
        if (annot.get("/Subtype") != "/Link" or not isinstance(action, DictionaryObject)
                or action.get("/S") != "/URI"
                or any(key in annot for key in ("/AP", "/BS", "/QuadPoints", "/AA"))
                or annot.get("/Border") != [0, 0, 0]):
            raise VectorUnsupported("unsupported_annotation")
        target = action.get("/URI")
        if (not isinstance(target, str) or "/Next" in action or ":" not in target
                or target.partition(":")[0].lower() not in _EXTERNAL_SCHEMES):
            omitted += 1
            continue
        rect = annot.get("/Rect")
        if not isinstance(rect, ArrayObject) or len(rect) != 4 or not all(
            isinstance(v, (int, float)) and math.isfinite(v) for v in rect
        ):
            raise VectorUnsupported("invalid_annotation_rectangle")
        x0, y0, x1, y1 = rect
        points = [(a*x + c*y + e, height - (b*x + d*y + f)) for x in (x0, x1) for y in (y0, y1)]
        xs, ys = zip(*points)
        links.append(((min(xs), min(ys), max(xs), max(ys)), target, int(annot.get("/F", 0))))
    return links, omitted


def _protected_ranges(document, index, links):
    """Protect text, linked areas, and local drawings from cuts."""
    if document.page_char_count(index) > _MAX_ITEMS:
        raise PaginationLimitError("native_character_budget")
    snapshot = document[index].get_snapshot()
    width, height = snapshot.page_size
    chars = snapshot.text_geometry.chars
    boxes = [char["bbox"] for char in chars if char["char"].strip()]
    char_boxes = sorted(boxes, key=lambda box: box[1])
    tops = [box[1] for box in char_boxes]
    boxes.extend(rect for rect, _, _ in links)
    # A scan that could not be extracted must not be cut by vector geometry alone.
    boxes.extend(document.get_page_image_bboxes(index))

    # Keep a large heading with the next aligned body line.
    sizes = [char["font"]["size"] for char in chars if char["char"].strip() and char["font"]["size"] > 0]
    if sizes:
        body_size = median(sizes)
        lines = sorted(snapshot.get_lines(), key=lambda line: line["bbox"][1])
        line_tops = [line["bbox"][1] for line in lines]
        for line in lines:
            fonts = [span["font"]["size"] for span in line["spans"] if span["text"].strip()]
            if not fonts or median(fonts) < 1.1 * body_size:
                continue
            x0, y0, x1, y1 = line["bbox"]
            for pos in range(bisect_left(line_tops, y1), bisect_right(line_tops, y1 + 3 * median(fonts))):
                left, top, right, bottom = lines[pos]["bbox"]
                if top > y0 and (min(x1, right) > max(x0, left) or abs(x0 - left) <= 4 * body_size):
                    boxes.append((min(x0, left), y0, max(x1, right), max(y1, bottom)))
                    break

    for path in snapshot.vector_geometry.path_infos:
        if not (path.fill_visible or path.stroke_visible):
            continue
        x0, y0, x1, y1 = path.bbox
        w, h = x1 - x0, y1 - y0
        if (w >= width * 0.95 and h >= height * 0.95) or (w <= 2 and h > width * 3):
            continue
        if h > width * 0.5 or (w >= width * 0.35 and h > 40):
            enclosed = 0
            for pos in range(bisect_left(tops, y0), bisect_left(tops, y1)):
                left, _, right, bottom = char_boxes[pos]
                if x0 <= left and right <= x1 and bottom <= y1:
                    enclosed += 1
                    if enclosed == 3:
                        break
            if enclosed == 3:
                continue
        boxes.append(path.bbox)

    return _merge_intervals((max(0., y0 - 1), min(height, y1 + 1)) for _, y0, _, y1 in boxes
                            if y1 > 0 and y0 < height and y0 <= y1)


def _merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(end, merged[-1][1])
        else:
            merged.append((start, end))
    return merged


def _plan_cuts(height, target, protected, max_pages):
    """Choose a nearby unoccupied boundary and cap the height of every derived page."""
    cuts = [0.]
    gaps = [(left, right) for left, right in zip(
        [0., *(end for _, end in protected)], [*(start for start, _ in protected), height], strict=True,
    ) if right - left >= 2.]
    while height - cuts[-1] > 1.5 * target:
        if len(cuts) >= max_pages:
            raise PaginationLimitError("output_page_budget")
        start = cuts[-1]
        ideal = start + target
        lower, upper = start + 0.65 * target, min(start + 1.5 * target, height - 0.40 * target)
        candidates = []
        for left, right in gaps:
            low, high = max(lower, left + 0.5), min(upper, right - 0.5)
            if low <= high:
                candidates.append(min(max(ideal, low), high))
        if not candidates:
            raise VectorUnsupported("no_safe_cut")
        cuts.append(min(candidates, key=lambda cut: abs(cut - ideal)))
    return (*cuts, height)


def _validate_options(target_aspect_ratio, max_pages):
    if not math.isfinite(target_aspect_ratio) or target_aspect_ratio <= 0:
        raise ValueError("target_aspect_ratio must be finite and positive")
    if type(max_pages) is not int or max_pages < 2:
        raise ValueError("max_pages must be an integer of at least 2")


def _image_cuts(image, target_aspect_ratio, max_pages, link_rows=()):
    target = image.width * target_aspect_ratio
    if image.height > 1.5 * target * max_pages:
        raise PaginationLimitError("output_page_budget")
    protected = _merge_intervals([*occupied_rows(image), *link_rows])
    cuts = _plan_cuts(image.height, target, protected, max_pages)
    return tuple(round(cut) for cut in cuts)


def prepare_image_pdf(image_bytes: bytes, *, dpi: float = 200, target_aspect_ratio: float = math.sqrt(2),
                      max_pages: int = 128) -> PreparedImagePdf:
    """Convert one image to a PDF, splitting only across full-width near-white gaps."""
    if not isinstance(image_bytes, bytes):
        raise ValueError("Expected image bytes")
    if len(image_bytes) > _MAX_BYTES:
        raise PaginationLimitError("input_byte_budget")
    _validate_options(target_aspect_ratio, max_pages)
    if not math.isfinite(dpi) or dpi <= 0:
        raise ValueError("dpi must be finite and positive")
    image, profile = normalized_image(image_bytes)
    with image, PdfWriter() as writer, BytesIO() as output:
        reason = None
        cuts = (0, image.height)
        if image.height > 1.5 * image.width * target_aspect_ratio:
            try:
                cuts = _image_cuts(image, target_aspect_ratio, max_pages)
            except VectorUnsupported as exc:
                reason = str(exc)
        else:
            reason = "not_long"
        mapping = tuple(zip(cuts, cuts[1:]))
        color = image_color_space(writer, profile)
        points_per_pixel = 72 / dpi
        if not (0 < points_per_pixel < math.inf and math.isfinite(points_per_pixel * max(image.size))):
            raise ValueError("Invalid physical page size for the requested dpi")
        for start, end in mapping:
            write_image_page(writer, image, start, end,
                             image.width * points_per_pixel, (end - start) * points_per_pixel, color)
        writer.write(output)
        if output.tell() > _MAX_BYTES:
            raise PaginationLimitError("output_byte_budget")
        return PreparedImagePdf(output.getvalue(), image.size, mapping, reason)


def _write_links(writer, page_index, links, top, bottom, width):
    for (x0, y0, x1, y1), target, flags in links:
        left, right = max(0., x0), min(width, x1)
        start, end = max(top, y0), min(bottom, y1)
        if left >= right or start >= end:
            continue
        writer.add_annotation(page_index, DictionaryObject({
            NameObject("/Subtype"): NameObject("/Link"),
            NameObject("/Rect"): ArrayObject([FloatObject(v) for v in (left, bottom - end, right, bottom - start)]),
            NameObject("/Border"): ArrayObject([NumberObject(0)] * 3),
            NameObject("/F"): NumberObject(flags),
            NameObject("/A"): DictionaryObject({NameObject("/S"): NameObject("/URI"),
                                                  NameObject("/URI"): TextStringObject(target)}),
        }))


def prepare_long_page_pdf(pdf_bytes: bytes, *, target_aspect_ratio: float = math.sqrt(2),
                          max_pages: int = 128) -> PreparedLongPagePdf:
    """Split long PDF pages with verified vectors or lossless full-page image extraction."""
    if not isinstance(pdf_bytes, bytes) or not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError("Expected PDF bytes")
    _validate_options(target_aspect_ratio, max_pages)
    if len(pdf_bytes) > _MAX_BYTES:
        raise PaginationLimitError("input_byte_budget")
    reader = PdfReader(BytesIO(pdf_bytes), strict=True)
    if reader.is_encrypted:
        return PreparedLongPagePdf(pdf_bytes, reason="encrypted_pdf")
    catalog = reader.trailer["/Root"]
    mappings = ()
    try:
        sizes = [_geometry(page)[1] for page in reader.pages]
        mappings = tuple(PagePaginationMapping(i, i, (0., h), "passthrough") for i, (_, h) in enumerate(sizes))
        long_pages = {i for i, (w, h) in enumerate(sizes) if h > 1.5 * w * target_aspect_ratio}
        if not long_pages:
            return PreparedLongPagePdf(pdf_bytes, mappings, "not_long")
        if any(key in catalog for key in ("/AcroForm", "/OCProperties", "/StructTreeRoot", "/Outlines", "/Names",
                                                "/Dests", "/OpenAction", "/AA", "/PageLabels")):
            raise VectorUnsupported("unsupported_document_structure")
        if any(page.get("/UserUnit", 1) != 1 or any(key in page for key in ("/AA", "/VP")) for page in reader.pages):
            raise VectorUnsupported("unsupported_page_structure")
        # Internal links on untouched pages may still point at a page whose index will change.
        for i, page in enumerate(reader.pages):
            if i not in long_pages:
                _source_links(page)

        result_mappings = []
        omitted_links = 0
        with PDFDocument(pdf_bytes) as native, PdfWriter() as writer:
            writer.pdf_header = max(writer.pdf_header, reader.pdf_header)
            copy_metadata(reader, writer)
            for i, (page, (width, height)) in enumerate(zip(reader.pages, sizes, strict=True)):
                if i not in long_pages:
                    writer.add_page(page)
                    result_mappings.append(PagePaginationMapping(len(result_mappings), i, (0., height), "passthrough"))
                    continue
                links, omitted = _source_links(page)
                omitted_links += omitted
                operations = check_resources(page, reader)
                if not operations:
                    raise VectorUnsupported("empty_long_page")
                reserved = len(result_mappings) + len(sizes) - i - 1
                image = extract_full_page_image(page, operations)
                if image is not None:
                    with image:
                        scale = height / image.height
                        link_rows = [(max(0, math.floor(y0 / scale)), min(image.height, math.ceil(y1 / scale)))
                                     for (_, y0, _, y1), _, _ in links if y1 > 0 and y0 < height]
                        cuts_px = _image_cuts(image, target_aspect_ratio, max_pages - reserved, link_rows)
                        color = image_color_space(writer)
                        for start, end in zip(cuts_px, cuts_px[1:]):
                            top = start * scale
                            bottom = height if end == image.height else end * scale
                            output_index = len(result_mappings)
                            write_image_page(writer, image, start, end, width, bottom - top, color)
                            _write_links(writer, output_index, links, top, bottom, width)
                            result_mappings.append(PagePaginationMapping(output_index, i, (top, bottom), "extract_image"))
                    continue
                cuts = _plan_cuts(height, width * target_aspect_ratio, _protected_ranges(native, i, links), max_pages - reserved)
                slices = build_slices(page, reader, cuts, operations)
                verify_slices(native, i, slices, cuts, width)
                resources = clone_resources(page, writer)
                segmented = PdfReader(BytesIO(slices))
                for segment, (top, bottom) in zip(segmented.pages, zip(cuts, cuts[1:]), strict=True):
                    output_index = len(result_mappings)
                    output_page = writer.add_page(segment, excluded_keys=("/Resources",))
                    output_page[NameObject("/Resources")] = resources
                    _write_links(writer, output_index, links, top, bottom, width)
                    result_mappings.append(PagePaginationMapping(output_index, i, (top, bottom), "vector_split"))
            with BytesIO() as output:
                writer.write(output)
                if output.tell() > _MAX_BYTES:
                    raise PaginationLimitError("output_byte_budget")
                return PreparedLongPagePdf(output.getvalue(), tuple(result_mappings), omitted_links=omitted_links)
    except VectorUnsupported as exc:
        return PreparedLongPagePdf(pdf_bytes, mappings, str(exc))
