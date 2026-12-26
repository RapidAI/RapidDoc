# Native protection adapted from DocVortex c5aa46c (MIT).
"""Opt-in pagination for PDFs with unusually tall pages."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from io import BytesIO
import math
from statistics import median
from tempfile import TemporaryFile
from typing import Literal

from pypdf import PdfReader, PdfWriter
from pypdf.errors import PdfReadError
from pypdf.generic import ArrayObject, DictionaryObject, FloatObject, NameObject, NumberObject, TextStringObject

from . import _pagination_png
from ._pagination_image import (
    _FOLD_PAGE_KEY, extract_full_page_image, image_color_space, normalized_image,
    normalized_image_with_meta, occupied_rows, write_encoded_image_page, write_image_page,
    write_image_x_page,
)
from ._pagination_wide_folds import find_wide_folds
from ._pagination_raster import MAX_RASTER_PIXELS, RasterPage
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
    strategy: Literal["passthrough", "vector_split", "extract_image", "render_page"]
    fallback_reason: str | None = None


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
    """A PDF containing exact normalized RGB slices and their half-open source intervals."""

    pdf_bytes: bytes
    source_size_px: tuple[int, int]
    source_y_ranges_px: tuple[tuple[int, int], ...]
    reason: str | None = None
    axis: Literal["y", "x"] = "y"
    source_x_ranges_px: tuple[tuple[int, int], ...] = ()
    jpeg_draft_divisor: int = 1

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


def _protected_ranges(document, index, links, target):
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
        # A grid or chart can be one stroked path containing many labels.
        # Keep it together when it fits on a slice, even if it encloses text.
        if path.stroke_visible and path.segment_count >= 8 and h <= target:
            boxes.append(path.bbox)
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
                      max_pages: int = 128, allow_folds: bool = True) -> PreparedImagePdf:
    """Convert one image to a PDF, splitting tall pages vertically or wide foldouts horizontally."""
    if not isinstance(image_bytes, bytes):
        raise ValueError("Expected image bytes")
    if len(image_bytes) > _MAX_BYTES:
        raise PaginationLimitError("input_byte_budget")
    _validate_options(target_aspect_ratio, max_pages)
    if not math.isfinite(dpi) or dpi <= 0:
        raise ValueError("dpi must be finite and positive")
    info = _pagination_png.probe(image_bytes, target_aspect_ratio)
    if info:
        return _prepare_banded_png(image_bytes, info, target_aspect_ratio, max_pages, dpi)
    image, profile, original_size, jpeg_divisor = normalized_image_with_meta(image_bytes)
    orig_w, orig_h = original_size
    with image, PdfWriter() as writer, BytesIO() as output:
        reason = None
        axis: Literal["y", "x"] = "y"
        cuts = (0, image.height)
        x_mapping: tuple[tuple[int, int], ...] = ()
        if orig_h > 1.5 * orig_w * target_aspect_ratio:
            try:
                cuts = _image_cuts(image, target_aspect_ratio, max_pages)
            except VectorUnsupported as exc:
                reason = str(exc)
        elif allow_folds and orig_w >= 1.8 * orig_h and image.height >= 300:
            folds = find_wide_folds(image.tobytes(), image.width, image.height, max_pages=max_pages)
            if folds is not None:
                axis = "x"
                x_mapping = tuple(zip(folds, folds[1:]))
            else:
                reason = "not_long"
        else:
            reason = "not_long"
        color = image_color_space(writer, profile)
        points_per_pixel = 72 / dpi
        if not (0 < points_per_pixel < math.inf and math.isfinite(points_per_pixel * max(image.size))):
            raise ValueError("Invalid physical page size for the requested dpi")
        if axis == "x":
            y_mapping = tuple((0, image.height) for _ in x_mapping)
            for start_x, end_x in x_mapping:
                write_image_x_page(
                    writer, image, start_x, end_x,
                    (end_x - start_x) * points_per_pixel, image.height * points_per_pixel, color,
                )
        else:
            y_mapping = tuple(zip(cuts, cuts[1:]))
            for start, end in y_mapping:
                write_image_page(writer, image, start, end,
                                 image.width * points_per_pixel, (end - start) * points_per_pixel, color)
        writer.write(output)
        if output.tell() > _MAX_BYTES:
            raise PaginationLimitError("output_byte_budget")
        return PreparedImagePdf(
            output.getvalue(), image.size, y_mapping, reason,
            axis=axis, source_x_ranges_px=x_mapping, jpeg_draft_divisor=jpeg_divisor,
        )


def _prepare_banded_png(data, info, ratio, max_pages, dpi):
    width, height, _ = info
    target = width * ratio
    if height > 1.5 * target * max_pages:
        raise PaginationLimitError("output_page_budget")
    scale = 72 / dpi
    if not (0 < scale and math.isfinite(scale * max(width, height))):
        raise ValueError("Invalid physical page size for the requested dpi")
    with TemporaryFile() as spool, PdfWriter() as writer, BytesIO() as output:
        protected = _pagination_png.scan(data, info, spool)
        reason = None
        try:
            cuts = tuple(round(cut) for cut in _plan_cuts(height, target, protected, max_pages))
        except VectorUnsupported as exc:
            reason = str(exc)
            cuts = (0, height)
        mapping = tuple(zip(cuts, cuts[1:]))
        spool.seek(0)
        color = image_color_space(writer)
        for start, end in mapping:
            rows = end - start
            payload = _pagination_png.encode(spool, rows * width * 3)
            write_encoded_image_page(writer, payload, width, rows, width * scale, rows * scale, color)
        writer.write(output)
        if output.tell() > _MAX_BYTES:
            raise PaginationLimitError("output_byte_budget")
        return PreparedImagePdf(output.getvalue(), (width, height), mapping, reason)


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


def _link_rows(links, points_per_pixel, height_px, height_pt):
    return [(max(0, math.floor(y0 / points_per_pixel)), min(height_px, math.ceil(y1 / points_per_pixel)))
            for (_, y0, _, y1), _, _ in links if y1 > 0 and y0 < height_pt]


def _write_raster_slices(writer, native, index, size, links, target_aspect_ratio, max_pages,
                         dpi, pixel_budget, mappings, fallback_reason):
    width, height = size
    with native._open_page(index) as page:
        raster = RasterPage(page, width, height, dpi, pixel_budget)
        target = width * target_aspect_ratio * raster.scale
        if max_pages < 2 or raster.height - 1 >= 1.5 * target * max_pages:
            raise PaginationLimitError("output_page_budget")
        link_rows = _link_rows(links, 1 / raster.scale, raster.height, height)
        protected = _merge_intervals([*raster.occupied_rows(), *link_rows])
        cuts = tuple(round(cut) for cut in _plan_cuts(raster.height, target, protected, max_pages))
        if len(cuts) < 3 or any(start >= end for start, end in zip(cuts, cuts[1:])):
            raise VectorUnsupported("no_safe_cut")
        color = image_color_space(writer)
        for start, end in zip(cuts, cuts[1:]):
            top = start / raster.scale
            bottom = height if end == raster.height else end / raster.scale
            output_index = len(mappings)
            write_encoded_image_page(writer, raster.encode(start, end), raster.width, end - start,
                                     width, bottom - top, color)
            _write_links(writer, output_index, links, top, bottom, width)
            mappings.append(PagePaginationMapping(output_index, index, (top, bottom), "render_page", fallback_reason))
        return raster.width * raster.height


def prepare_long_page_pdf(pdf_bytes: bytes, *, target_aspect_ratio: float = math.sqrt(2),
                          max_pages: int = 128,
                          native_strategy: Literal["vector", "auto", "raster"] = "vector",
                          raster_dpi: float = 144) -> PreparedLongPagePdf:
    """Split long PDF pages, optionally rendering them in bounded stripes."""
    if not isinstance(pdf_bytes, bytes) or not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError("Expected PDF bytes")
    _validate_options(target_aspect_ratio, max_pages)
    if native_strategy not in ("vector", "auto", "raster"):
        raise ValueError("native_strategy must be vector, auto, or raster")
    if not math.isfinite(raster_dpi) or raster_dpi <= 0:
        raise ValueError("raster_dpi must be finite and positive")
    if len(pdf_bytes) > _MAX_BYTES:
        raise PaginationLimitError("input_byte_budget")
    mappings = ()
    try:
        try:
            reader = PdfReader(BytesIO(pdf_bytes), strict=True)
            if reader.is_encrypted:
                return PreparedLongPagePdf(pdf_bytes, reason="encrypted_pdf")
            catalog = reader.trailer["/Root"]
            sizes = [_geometry(page)[1] for page in reader.pages]
        except (PdfReadError, UnicodeDecodeError, KeyError, IndexError) as error:
            # Only bypass strict structure errors for a source PDFium can still read.
            try:
                with PDFDocument(pdf_bytes) as native:
                    if not len(native):
                        raise error
                    for index in range(len(native)):
                        native.page_size(index)
            except Exception as native_error:
                raise error from native_error
            return PreparedLongPagePdf(pdf_bytes, reason="unreadable_pdf_structure")
        mappings = tuple(PagePaginationMapping(i, i, (0., h), "passthrough") for i, (_, h) in enumerate(sizes))
        long_pages = {
            i for i, (w, h) in enumerate(sizes)
            if h > 1.5 * w * target_aspect_ratio and reader.pages[i].get(_FOLD_PAGE_KEY) != 1
        }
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
        pixel_budget = MAX_RASTER_PIXELS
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
                operations, has_form_text = check_resources(page, reader)
                if has_form_text and native_strategy == "vector":
                    raise VectorUnsupported("text_in_form")
                if not operations:
                    raise VectorUnsupported("empty_long_page")
                reserved = len(result_mappings) + len(sizes) - i - 1
                remaining = max_pages - reserved
                image = extract_full_page_image(page, operations) if native_strategy != "raster" else None
                if image is not None:
                    with image:
                        scale = height / image.height
                        link_rows = _link_rows(links, scale, image.height, height)
                        cuts_px = _image_cuts(image, target_aspect_ratio, remaining, link_rows)
                        color = image_color_space(writer)
                        for start, end in zip(cuts_px, cuts_px[1:]):
                            top = start * scale
                            bottom = height if end == image.height else end * scale
                            output_index = len(result_mappings)
                            write_image_page(writer, image, start, end, width, bottom - top, color)
                            _write_links(writer, output_index, links, top, bottom, width)
                            result_mappings.append(PagePaginationMapping(output_index, i, (top, bottom), "extract_image"))
                    continue
                raster_reason = None
                if native_strategy != "raster":
                    try:
                        if has_form_text:
                            raise VectorUnsupported("text_in_form")
                        target = width * target_aspect_ratio
                        cuts = _plan_cuts(height, target, _protected_ranges(native, i, links, target), remaining)
                        slices = build_slices(page, reader, cuts, operations)
                        verify_slices(native, i, slices, cuts, width)
                    except VectorUnsupported as exc:
                        if native_strategy == "vector":
                            raise
                        raster_reason = str(exc)
                if native_strategy == "raster" or raster_reason is not None:
                    pixel_budget -= _write_raster_slices(writer, native, i, (width, height), links,
                                                         target_aspect_ratio, remaining, raster_dpi, pixel_budget,
                                                         result_mappings, raster_reason)
                    continue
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
