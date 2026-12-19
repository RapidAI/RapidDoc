# Copyright (c) Opendatalab. All rights reserved.
import math
from typing import Any, List

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from ctypes import c_float, c_int, c_void_p, cast
from pdftext.pdf.chars import deduplicate_chars, get_chars
from pdftext.pdf.pages import assign_scripts, get_blocks, get_lines, get_spans

from rapid_doc._vendor.docvortex_core.foundation._symbol_fonts import decode_canonical_symbol_pua, is_canonical_symbol_font
from rapid_doc.utils.pdf_classify import _get_pdfium_page_object_bounds

try:
    from pdftext.pdf.chars import PageChars
    from pdftext.schema import Bbox
except ImportError:  # pdftext 0.6.x
    PageChars = None
    Bbox = None

from rapid_doc.utils.pdfium_guard import close_pdfium_child, pdfium_guard

NEAR_IDENTICAL_CHAR_BBOX_TOLERANCE = 1.0
OFFSET_DUPLICATE_CHAR_BBOX_TOLERANCE = 2.5
OFFSET_DUPLICATE_TRANSLATION_TOLERANCE = 0.1
OFFSET_DUPLICATE_MIN_BBOX_OVERLAP_RATIO = 0.45


def _is_page_chars(chars: Any) -> bool:
    """Return whether chars uses pdftext 0.7's column-oriented container."""
    return PageChars is not None and isinstance(chars, PageChars)


def _materialize_page_chars(chars) -> list[dict[str, Any]]:
    """Convert pdftext 0.7 PageChars to RapidDoc's legacy char dictionaries."""
    boxes = chars.boxes.tolist()
    rotations = chars.rotations.tolist()
    font_ids = chars.font_ids.tolist()
    char_indices = chars.char_indices.tolist()
    return [
        {
            "bbox": Bbox([float(value) for value in boxes[index]]),
            "char": chars.text[index],
            "rotation": float(rotations[index]),
            "font": chars.fonts[int(font_ids[index])],
            "char_idx": int(char_indices[index]),
        }
        for index in range(len(chars))
    ]


def _ensure_legacy_chars(chars) -> list[dict[str, Any]]:
    """Expose one stable char schema to RapidDoc across pdftext versions."""
    if _is_page_chars(chars):
        return _materialize_page_chars(chars)
    return chars


def _bbox_coords(char: dict[str, Any]) -> list[float]:
    bbox = char.get("bbox")
    bbox = getattr(bbox, "bbox", bbox)
    return [float(value) for value in bbox]


def _restore_surrogate_pairs(chars, textpage):
    restored = []
    for char in chars:
        if restored and char["char"] == "\ufffd" and restored[-1]["char"] == "\ufffd":
            first = restored[-1]
            index = first.get("char_idx")
            if index is not None and char.get("char_idx") == index + 1:
                high = pdfium_c.FPDFText_GetUnicode(textpage, index)
                low = pdfium_c.FPDFText_GetUnicode(textpage, index + 1)
                if 0xD800 <= high <= 0xDBFF and 0xDC00 <= low <= 0xDFFF:
                    first["char"] = chr(0x10000 + ((high - 0xD800) << 10) + low - 0xDC00)
                    a, b = _bbox_coords(first), _bbox_coords(char)
                    first["bbox"] = type(first["bbox"])([
                        min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])
                    ])
                    continue
        restored.append(char)
    return restored


def _text_clips(page):
    """Index simple page-space clips only. Form objects need a parent transform."""
    raw = pdfium_c
    clips = {}
    count = raw.FPDFPage_CountObjects(page)
    if count > 20000:
        return clips
    for i in range(count):
        obj = raw.FPDFPage_GetObject(page, i)
        if not obj or raw.FPDFPageObj_GetType(obj) != raw.FPDF_PAGEOBJ_TEXT:
            continue
        clip = raw.FPDFPageObj_GetClipPath(obj)
        if not clip or raw.FPDFClipPath_CountPaths(clip) != 1:
            continue
        n = raw.FPDFClipPath_CountPathSegments(clip, 0)
        if n not in (4, 5):
            continue
        xs, ys = [], []
        x, y = c_float(), c_float()
        for j in range(n):
            seg = raw.FPDFClipPath_GetPathSegment(clip, 0, j)
            if not seg or not raw.FPDFPathSegment_GetPoint(seg, x, y):
                break
            xs.append(x.value)
            ys.append(y.value)
        else:
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
            if not all(map(math.isfinite, xs + ys)) or x0 >= x1 or y0 >= y1:
                continue
            # Many exporters apply a page-sized clip to every text run.
            left, bottom, right, top = c_float(), c_float(), c_float(), c_float()
            if raw.FPDFPageObj_GetBounds(obj, left, bottom, right, top):
                if x0 <= left.value <= right.value <= x1 and y0 <= bottom.value <= top.value <= y1:
                    continue
            clips[cast(obj, c_void_p).value] = x0, y0, x1, y1
    return clips


def _outside_text_clip(textpage, index, clips):
    obj = pdfium_c.FPDFText_GetTextObject(textpage, index)
    clip = clips.get(cast(obj, c_void_p).value)
    if clip is None:
        return False
    # Both boxes are in unrotated PDF coordinates. Keep partial glyphs and
    # uncertain geometry, including synthetic spaces and hidden OCR layers.
    try:
        left, bottom, right, top = textpage.get_charbox(index)
    except pdfium.PdfiumError:
        return False
    return (left < right and bottom < top and
            (right < clip[0] or left > clip[2] or top < clip[1] or bottom > clip[3]))


def _filter_clipped_chars(chars, textpage, clips):
    if not _is_page_chars(chars):
        return [c for c in chars if c["char"].isspace() or not _outside_text_clip(textpage, c["char_idx"], clips)]
    keep = np.fromiter(
        (ch.isspace() or not _outside_text_clip(textpage, int(i), clips)
         for ch, i in zip(chars.text, chars.char_indices)),
        dtype=bool, count=len(chars),
    )
    if keep.all():
        return chars
    return PageChars(
        "".join(ch for ch, retain in zip(chars.text, keep) if retain),
        chars.codes[keep], chars.rotations[keep], chars.boxes[keep],
        chars.font_ids[keep], chars.fonts, chars.char_indices[keep],
    )


def _visible_chars(chars, width, height):
    for char in chars:
        left, top, right, bottom = _bbox_coords(char)
        if char["char"] in ("\r", "\n") or (left < width and right > 0 and top < height and bottom > 0):
            yield char


def _get_visible_char_signature(
    char: dict[str, Any],
) -> tuple[str, tuple[Any, Any, Any, Any], float]:
    """生成不含坐标的可见字符签名。"""
    font = char.get("font") or {}
    font_key = (
        font.get("name"),
        font.get("flags"),
        font.get("size"),
        font.get("weight"),
    )
    rotation_key = round(float(char.get("rotation") or 0.0), 3)
    return char.get("char", ""), font_key, rotation_key


def _calculate_bbox_overlap_in_smaller_area(
    bbox_a: list[float],
    bbox_b: list[float],
) -> float:
    """计算两个字符框交集占较小字符框面积的比例。"""
    intersection_width = max(
        0.0,
        min(bbox_a[2], bbox_b[2]) - max(bbox_a[0], bbox_b[0]),
    )
    intersection_height = max(
        0.0,
        min(bbox_a[3], bbox_b[3]) - max(bbox_a[1], bbox_b[1]),
    )
    bbox_a_area = max(0.0, bbox_a[2] - bbox_a[0]) * max(
        0.0, bbox_a[3] - bbox_a[1]
    )
    bbox_b_area = max(0.0, bbox_b[2] - bbox_b[0]) * max(
        0.0, bbox_b[3] - bbox_b[1]
    )
    smaller_area = min(bbox_a_area, bbox_b_area)
    if smaller_area == 0:
        return 0.0
    return intersection_width * intersection_height / smaller_area


def _is_adjacent_offset_duplicate_char(
    previous_char: dict[str, Any],
    current_char: dict[str, Any],
) -> bool:
    """识别相邻字符中由对角平移阴影产生的第二个重复字符。"""
    if _get_visible_char_signature(previous_char) != _get_visible_char_signature(
        current_char
    ):
        return False

    previous_bbox = _bbox_coords(previous_char)
    current_bbox = _bbox_coords(current_char)
    x_start_offset = current_bbox[0] - previous_bbox[0]
    y_start_offset = current_bbox[1] - previous_bbox[1]
    x_end_offset = current_bbox[2] - previous_bbox[2]
    y_end_offset = current_bbox[3] - previous_bbox[3]

    if (
        abs(x_start_offset - x_end_offset) > OFFSET_DUPLICATE_TRANSLATION_TOLERANCE
        or abs(y_start_offset - y_end_offset)
        > OFFSET_DUPLICATE_TRANSLATION_TOLERANCE
    ):
        return False

    if not (
        NEAR_IDENTICAL_CHAR_BBOX_TOLERANCE
        < abs(x_start_offset)
        <= OFFSET_DUPLICATE_CHAR_BBOX_TOLERANCE
        and NEAR_IDENTICAL_CHAR_BBOX_TOLERANCE
        < abs(y_start_offset)
        <= OFFSET_DUPLICATE_CHAR_BBOX_TOLERANCE
    ):
        return False

    return (
        _calculate_bbox_overlap_in_smaller_area(previous_bbox, current_bbox)
        >= OFFSET_DUPLICATE_MIN_BBOX_OVERLAP_RATIO
    )


def _deduplicate_adjacent_offset_chars(
    chars: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """移除 pdftext 常规去重未覆盖的相邻偏移重影字符。"""
    deduplicated_chars = []
    for char in chars:
        text = char.get("char", "")
        if not text or text.isspace():
            deduplicated_chars.append(char)
            continue
        if deduplicated_chars and _is_adjacent_offset_duplicate_char(
            deduplicated_chars[-1], char
        ):
            continue
        deduplicated_chars.append(char)
    return deduplicated_chars


def _legacy_chars_to_page_chars(chars):
    """Pack legacy chars for pdftext 0.7 get_spans; 0.6 keeps the list input."""
    if PageChars is None or _is_page_chars(chars):
        return chars

    fonts: list[dict[str, Any]] = []
    font_ids_by_key: dict[tuple[Any, ...], int] = {}
    text_parts, codes, rotations, boxes, font_ids, char_indices = [], [], [], [], [], []
    for fallback_index, char in enumerate(chars):
        text = str(char.get("char", ""))[:1] or "\uFFFD"
        font = char.get("font") or {}
        font_key = (
            font.get("name"), font.get("flags"), font.get("size"), font.get("weight")
        )
        font_id = font_ids_by_key.get(font_key)
        if font_id is None:
            font_id = len(fonts)
            font_ids_by_key[font_key] = font_id
            fonts.append(dict(font))
        text_parts.append(text)
        codes.append(ord(text))
        rotations.append(float(char.get("rotation") or 0.0))
        boxes.append(_bbox_coords(char))
        font_ids.append(font_id)
        char_indices.append(int(char.get("char_idx", fallback_index)))

    return PageChars(
        "".join(text_parts),
        np.asarray(codes, dtype=np.uint32),
        np.asarray(rotations, dtype=np.float64),
        np.asarray(boxes, dtype=np.float64).reshape((-1, 4)),
        np.asarray(font_ids, dtype=np.int32),
        fonts,
        np.asarray(char_indices, dtype=np.int64),
    )


class PdfGlyphResolver:
    """Lazily share page resources and verified font mappings within one PDF."""

    def __init__(self, data):
        self._data = data
        self._reader = None
        self._fonts = {}

    def recover(self, page_index, textpage, chars):
        names = {}
        indices = []
        for char in chars:
            text = char["char"]
            if len(text) != 1 or (ord(text) > 255 and not 0xf020 <= ord(text) <= 0xf0ff):
                continue
            font = char.get("font") or {}
            name = font.get("name") or ""
            if name not in names:
                names[name] = is_canonical_symbol_font(name)
            if text == "\0" or names[name] or (ord(text) <= 255 and (font.get("flags") or 0) & 4):
                indices.append(char["char_idx"])
        if not indices:
            return {}
        from io import BytesIO
        from pypdf import PdfReader
        from rapid_doc._vendor.docvortex_core.document.pdf.unicode_fallback import recover_page_unicode

        try:
            if self._data is not None:
                data, self._data = self._data, None
                self._reader = PdfReader(BytesIO(data))
            page = self._reader.pages[page_index] if self._reader is not None else None
        except Exception:
            page = None
        return recover_page_unicode(textpage, indices, page, self._fonts)


def get_page(
    page: pdfium.PdfPage,
    quote_loosebox: bool = True,
    superscript_height_threshold: float = 0.7,
    line_distance_threshold: float = 0.1,
    *, glyph_resolver=None, page_index=0,
) -> dict:
    page_chars = get_page_chars(page, quote_loosebox=quote_loosebox, glyph_resolver=glyph_resolver, page_index=page_index)
    lines = get_lines_from_chars(
        page_chars["chars"],
        superscript_height_threshold=superscript_height_threshold,
        line_distance_threshold=line_distance_threshold,
    )
    blocks = get_blocks(lines)
    error_indices = set(page_chars.get("unicode_map_errors", ()))
    if error_indices:
        for block in blocks:
            for line in block["lines"]:
                for span in line["spans"]:
                    for char in span["chars"]:
                        if char.get("char_idx") in error_indices:
                            char["unicode_map_error"] = True

    return {
        "size": page_chars["size"],
        "bbox": page_chars["bbox"],
        "width": page_chars["width"],
        "height": page_chars["height"],
        "rotation": page_chars["rotation"],
        "blocks": blocks,
        # Keep native characters for the pre-OCR ruled-table path.  They are
        # already extracted above, so this adds no PDFium pass.
        "chars": page_chars["chars"],
    }


def get_page_vector_lines(page: pdfium.PdfPage, max_depth: int = 8) -> list[dict]:
    """Extract axis-aligned PDF path segments in top-left page coordinates.

    Only line geometry is retained. Curves, fills and styling are deliberately
    ignored: the ruled-table detector needs borders, not a rendering model.
    Object bounds are used as a conservative rectangle fallback for PDF
    producers that encode cell borders as filled or closed paths.
    """
    with pdfium_guard():
        page_width, page_height = page.get_size()
        path_objects = list(
            page.get_objects(
                filter=(pdfium_c.FPDF_PAGEOBJ_PATH,),
                max_depth=max_depth,
            )
        )
    lines: list[dict] = []
    for obj in path_objects:
        try:
            with pdfium_guard():
                fill_mode, stroked = c_int(), c_int()
                if not pdfium_c.FPDFPath_GetDrawMode(obj.raw, fill_mode, stroked):
                    continue
                if not stroked.value:
                    # Many office/PDF generators draw table rules as filled
                    # hairline rectangles. Liteparse treats those as graphic
                    # primitives too; reduce each one to its center line.
                    if fill_mode.value == pdfium_c.FPDF_FILLMODE_NONE:
                        continue
                    left, bottom, right, top = _get_pdfium_page_object_bounds(obj)
                    width, height = abs(right-left), abs(top-bottom)
                    if min(width, height) <= 2.0 and max(width, height) > 1.0:
                        if width >= height:
                            y = page_height-(bottom+top)/2
                            lines.append({"x1": left, "y1": y, "x2": right, "y2": y})
                        else:
                            x = (left+right)/2
                            lines.append({"x1": x, "y1": page_height-top, "x2": x, "y2": page_height-bottom})
                        continue
                    # A filled rectangular border is commonly encoded as an
                    # even-odd compound path (outer rectangle + inner rectangle),
                    # not as a stroke. It has at least two closed 4-edge subpaths.
                    if pdfium_c.FPDFPath_CountSegments(obj.raw) < 9:
                        continue
                matrix = obj.get_matrix()
                a, b, c, d, e, f = matrix.get()
                count = pdfium_c.FPDFPath_CountSegments(obj.raw)
                points = []
                for idx in range(max(0, count)):
                    seg = pdfium_c.FPDFPath_GetPathSegment(obj.raw, idx)
                    if not seg:
                        continue
                    x, y = c_float(), c_float()
                    if not pdfium_c.FPDFPathSegment_GetPoint(seg, x, y):
                        continue
                    px = a * x.value + c * y.value + e
                    py = b * x.value + d * y.value + f
                    points.append((pdfium_c.FPDFPathSegment_GetType(seg), px, page_height - py))
                prev = None
                useful = 0
                for kind, x, y in points:
                    if kind == pdfium_c.FPDF_SEGMENT_MOVETO:
                        prev = (x, y)
                    elif kind == pdfium_c.FPDF_SEGMENT_LINETO and prev is not None:
                        x0, y0 = prev
                        if (abs(y-y0) <= 1.0 and abs(x-x0) > 1.0) or (abs(x-x0) <= 1.0 and abs(y-y0) > 1.0):
                            lines.append({"x1": x0, "y1": y0, "x2": x, "y2": y})
                            useful += 1
                        prev = (x, y)
                if useful == 0:
                    left, bottom, right, top = _get_pdfium_page_object_bounds(obj)
                    if right-left > 1.0 and top-bottom > 1.0:
                        y0, y1 = page_height-top, page_height-bottom
                        lines.extend([
                            {"x1": left, "y1": y0, "x2": right, "y2": y0},
                            {"x1": left, "y1": y1, "x2": right, "y2": y1},
                            {"x1": left, "y1": y0, "x2": left, "y2": y1},
                            {"x1": right, "y1": y0, "x2": right, "y2": y1},
                        ])
        except Exception:
            # A malformed decorative path must never make PDF parsing fail.
            continue
        finally:
            close_pdfium_child(obj)
    return lines


def get_page_chars(
    page: pdfium.PdfPage,
    textpage=None,
    quote_loosebox: bool = True,
    page_char_count: int | None = None,
    *, glyph_resolver=None, page_index=0,
) -> dict:
    """轻量读取页面字符坐标，供只需要 char 级信息的路径复用。"""
    owns_textpage = textpage is None
    try:
        with pdfium_guard():
            if textpage is None:
                textpage = page.get_textpage()
            page_bbox: List[float] = page.get_bbox()
            page_width = math.ceil(abs(page_bbox[2] - page_bbox[0]))
            page_height = math.ceil(abs(page_bbox[1] - page_bbox[3]))

            page_rotation = 0
            try:
                page_rotation = page.get_rotation()
            except Exception:
                pass

            if page_char_count is None:
                page_char_count = textpage.count_chars()

            chars = get_chars(textpage, page_bbox, page_rotation, quote_loosebox)
            if ("\ufffd" in chars.text if _is_page_chars(chars)
                    else any(char["char"] == "\ufffd" for char in chars)):
                chars = _restore_surrogate_pairs(_ensure_legacy_chars(chars), textpage)
                chars = _legacy_chars_to_page_chars(chars)
            clips = _text_clips(page) if page_char_count else {}
            if clips:
                chars = _filter_clipped_chars(chars, textpage, clips)
            chars = _ensure_legacy_chars(deduplicate_chars(chars))
            page_size = page.get_size()
            width, height = page_size
            chars = _deduplicate_adjacent_offset_chars(list(_visible_chars(chars, width, height)))
            # PDFium can report a wrong but printable Unicode value. Keep sparse
            # source indices because pdftext rebuilds the character dictionaries.
            errors = set()
            replacements = glyph_resolver.recover(page_index, textpage, chars) if glyph_resolver else {}
            for char in chars:
                text = char["char"]
                index = char.get("char_idx")
                if index in replacements:
                    char["char"] = chr(replacements[index])
                    continue
                if glyph_resolver is None and "\uf020" <= text <= "\uf0ff" and len(text) == 1:
                    mapped = decode_canonical_symbol_pua((char.get("font") or {}).get("name") or "", ord(text))
                    if mapped is not None:
                        char["char"] = chr(mapped)
                        continue
                if index is not None and not text.isspace() and pdfium_c.FPDFText_HasUnicodeMapError(textpage, index) == 1:
                    errors.add(index)
    finally:
        if owns_textpage:
            close_pdfium_child(textpage)

    return {
        "size": page_size,
        "bbox": page_bbox,
        "width": page_width,
        "height": page_height,
        "rotation": page_rotation,
        "char_count": page_char_count,
        "unicode_map_errors": sorted(errors),
        "chars": chars,
    }


def get_lines_from_chars(
    chars,
    superscript_height_threshold: float = 0.7,
    line_distance_threshold: float = 0.1,
):
    """从已提取的字符构建 pdftext lines，避免重复读取 PDFium textpage。"""
    chars = _legacy_chars_to_page_chars(chars)
    spans = get_spans(
        chars,
        superscript_height_threshold=superscript_height_threshold,
        line_distance_threshold=line_distance_threshold,
    )
    lines = get_lines(spans)
    assign_scripts(
        lines,
        height_threshold=superscript_height_threshold,
        line_distance_threshold=line_distance_threshold,
    )
    return lines
