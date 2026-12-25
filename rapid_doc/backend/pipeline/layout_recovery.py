# Copyright (c) RapidAI. All rights reserved.
"""Recover runs of text lines missed by the model layout."""

from functools import lru_cache
from math import isfinite
from unicodedata import normalize

import cv2
import numpy as np
from bs4 import BeautifulSoup

from .model_list import AtomicModel
from ...model.reading_order.xycut_plus import xycut_plus_sort
from ...utils.enum_class import CategoryId, ContentType
from ...utils.ocr_utils import get_ocr_result_list
from ...utils.span_block_fix import merge_spans_to_line


def _bounds(poly):
    xs, ys = poly[::2], poly[1::2]
    return float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))


def _poly(box):
    x0, y0, x1, y1 = box
    return [x0, y0, x1, y0, x1, y1, x0, y1]


def format_image_text(spans):
    text_spans = [
        {"bbox": _bounds(span["poly"]), "type": ContentType.TEXT, "text": span["text"].strip()}
        for span in spans
        if span["category_id"] == CategoryId.OcrText and span["text"].strip()
    ]
    return "\n".join(
        " ".join(span["text"] for span in sorted(line, key=lambda span: span["bbox"][0]))
        for line in merge_spans_to_line(text_spans)
    )


def _covered(line, regions):
    x0, y0, x1, y1 = line
    area = (x1 - x0) * (y1 - y0)
    return any(
        max(0, min(x1, right) - max(x0, left))
        * max(0, min(y1, bottom) - max(y0, top)) > area * 0.5
        for left, top, right, bottom in regions
    )


def _conflicts_with_recognized(line, layout):
    x0, y0, x1, y1 = line
    line_area = (x1 - x0) * (y1 - y0)
    for item in layout:
        category = item["category_id"]
        if item.get("layout_recovered_text") or category not in (
            CategoryId.OcrText, CategoryId.InterlineEquation_YOLO,
        ):
            continue
        content = item.get("text") if category == CategoryId.OcrText else item.get("latex")
        if not content or not content.strip():
            continue
        left, top, right, bottom = _bounds(item["poly"])
        area = (right - left) * (bottom - top)
        if category == CategoryId.OcrText:
            area = min(area, line_area)
        overlap = max(0, min(x1, right) - max(x0, left)) * max(0, min(y1, bottom) - max(y0, top))
        if area > 0 and overlap > 0.65 * area:
            return True
    return False


def _column_parts(line, regions):
    """Separate native runs only across a wide gutter confirmed by layout."""
    if line.get("rotation") or not line.get("bbox"):
        return None
    x0, y0, x1, y1 = line["bbox"]
    height = y1 - y0
    if height <= 0 or x1 - x0 < 3 * height:
        return None
    # Only inspect glyphs if independent text blocks intersect this baseline.
    cy = (y0 + y1) / 2
    owners = [b for b in regions if b[1] <= cy <= b[3] and b[0] < x1 and b[2] > x0]
    if len(owners) < 2 or min(b[2] for b in owners) >= max(b[0] for b in owners):
        return None
    chars = [c for span in line["spans"] for c in span["chars"]]
    visible = [(i, c["bbox"]) for i, c in enumerate(chars) if c["char"].strip()]
    if len(visible) < 2:
        return None
    starts = [0]
    for j in range(1, len(visible)):
        left, right = visible[j - 1][1], visible[j][1]
        if right[0] - left[2] < 2 * height:
            continue
        if any(a[0] <= left[0] and a[2] >= left[2] and a[2] < b[0]
               and b[0] <= right[0] and b[2] >= right[2] for a in owners for b in owners):
            starts.append(j)
    if len(starts) == 1:
        return None
    # Keep font, links and script metadata even when a run crosses font changes.
    parts = []
    for first, end in zip(starts, starts[1:] + [len(visible)]):
        lo, hi = visible[first][0], visible[end - 1][0] + 1
        spans = []
        offset = 0
        for span in line["spans"]:
            glyphs = span["chars"][max(0, lo - offset):max(0, hi - offset)]
            offset += len(span["chars"])
            if not glyphs:
                continue
            spans.append(dict(span, chars=glyphs, bbox=_glyph_box(glyphs, span["bbox"]),
                              text="".join(c["char"] for c in glyphs),
                              char_start_idx=glyphs[0].get("char_idx"),
                              char_end_idx=glyphs[-1].get("char_idx")))
        box = _glyph_box(chars[lo:hi], line["bbox"])
        if not any(b[0] <= (box[0] + box[2]) / 2 <= b[2] for b in owners):
            return None
        parts.append(dict(line, spans=spans, bbox=box))
    return parts


def _glyph_box(chars, source):
    boxes = [c["bbox"] for c in chars if c["char"].strip()] or [c["bbox"] for c in chars]
    return type(source)([min(b[0] for b in boxes), min(b[1] for b in boxes),
                         max(b[2] for b in boxes), max(b[3] for b in boxes)])


def split_native_columns(page, layout, scale):
    if not page.get("blocks") or page.get("rotate_label") in ("90", "180", "270"):
        return
    regions = [tuple(v / scale for v in _bounds(d["poly"])) for d in layout
               if d["category_id"] in (CategoryId.Title, CategoryId.Text)]
    if len(regions) < 2 or min(b[2] for b in regions) >= max(b[0] for b in regions):
        return
    for block in page["blocks"]:
        lines = block["lines"]
        for i in range(len(lines) - 1, -1, -1):
            parts = _column_parts(lines[i], regions)
            if parts:
                lines[i:i + 1] = parts


def _native_lines(page, scale):
    for block in page["blocks"]:
        for line in block["lines"]:
            chars = [char for span in line["spans"] for char in span["chars"]]
            visible = [char for char in chars if char["char"].strip()]
            if not visible:
                continue
            if line.get("rotation", 0):
                if len(visible) < 2:
                    continue
                left, top, right, bottom = visible[0]["bbox"]
                end_left, end_top, end_right, end_bottom = visible[-1]["bbox"]
                dx = (end_left + end_right - left - right) / 2
                dy = (end_top + end_bottom - top - bottom) / 2
                # PDFium may report a glyph's italic shear as its angle.
                if abs(dx) <= 2 * abs(dy):
                    continue
            # PDFium 的空白和换行字符可能把行框撑到可见文字之外。
            boxes = [tuple(char["bbox"]) if char.get("bbox") is not None else () for char in visible]
            if all(len(box) == 4 and all(map(isfinite, box))
                   and box[0] < box[2] and box[1] < box[3] for box in boxes):
                left, top, right, bottom = zip(*boxes)
                bbox = (min(left), min(top), max(right), max(bottom))
            else:
                bbox = line["bbox"]
            yield tuple(float(v) * scale for v in bbox), "".join(char["char"] for char in chars)


def disabled_region_text(
    layout,
    modes,
    pdf,
    scale,
    native,
    *,
    skip_recognized=False,
    skip_inside_tables=False,
):
    """Use native lines first and yield only regions that still need OCR."""
    lines = None
    table_boxes = (
        [_bounds(r["poly"]) for r in layout if r.get("category_id") == CategoryId.TableBody]
        if skip_inside_tables
        else []
    )
    for region in layout:
        cat = region["category_id"]
        mode = modes.get(cat)
        if not mode:
            continue
        is_formula = cat in (CategoryId.InterlineEquation_Layout, CategoryId.InterlineEquation_YOLO)
        if skip_recognized and is_formula and (region.get("latex") or "").strip():
            continue
        if table_boxes and is_formula:
            b = _bounds(region["poly"])
            cx, cy = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5
            if any(tb[0] <= cx <= tb[2] and tb[1] <= cy <= tb[3] for tb in table_boxes):
                continue
        region["disabled_mode"] = mode
        region.pop("latex", None)
        if cat == CategoryId.TableBody:
            region.pop("html", None)
            region.pop("text_fallback", None)
        if mode == "image":
            continue
        if native and pdf.get("rotate_label") not in ("90", "180", "270"):
            if lines is None:
                lines = list(_native_lines(pdf, scale)) if pdf.get("blocks") else []
            bounds = _bounds(region["poly"])
            spans = [{"category_id": CategoryId.OcrText, "poly": _poly(box), "text": text}
                     for box, text in lines if _covered(box, [bounds])]
            if apply_region_text(region, spans):
                continue
        yield region


def apply_region_text(region, spans):
    from html import escape
    from rapid_doc.model.table.fallback import plain_html

    valid = []
    for span in spans:
        if span["category_id"] != CategoryId.OcrText:
            continue
        # PDF math fonts can map glyphs to controls or private-use characters.
        text = "".join(c for c in (span.get("text") or "")
                       if c.isspace() or (c.isprintable() and c != "\ufffd")).strip()
        if text:
            valid.append(dict(span, text=text))
    if not valid:
        return False
    if region["category_id"] == CategoryId.TableBody:
        boxes = [list(zip(s["poly"][::2], s["poly"][1::2])) for s in valid]
        region["html"] = str(plain_html((boxes, [escape(s["text"]) for s in valid])))
        region["text_fallback"] = True
    else:
        region["fallback_text"] = format_image_text(valid)
    return True


def _table_text_key(text):
    return "".join(normalize("NFKC", text).casefold().split())


def _table_rows(html):
    soup = BeautifulSoup(html, "html.parser")
    return [_table_text_key(row.get_text()) for row in soup.find_all("tr")]


def filter_table_captions(spans, checks):
    """Defer a table-edge duplicate decision until native text is available."""
    if not checks:
        return spans
    rows = lru_cache(maxsize=None)(_table_rows)
    kept = []
    for span in spans:
        tables = checks.get(id(span))
        if tables:
            key = _table_text_key(span.get("content") or "")
            if not key or any(not rows(html) or any(key in row for row in rows(html)) for html in tables):
                continue
        kept.append(span)
    return kept


def _native_table_boundary_lines(lines, regions, tables):
    table_rows = lru_cache(maxsize=None)(_table_rows)

    for box, text in lines:
        left, top, right, bottom = box
        if right <= left or bottom <= top or _covered(box, regions):
            continue
        overlapping = [(bounds, item) for bounds, item in tables if _covered(box, [bounds])]
        if not overlapping:
            continue
        key = _table_text_key(text)
        if key and all(
            (top < bounds[1] < bottom or top < bounds[3] < bottom)
            and item.get("html")
            and (rows := table_rows(item["html"]))
            and not any(key in row for row in rows)
            for bounds, item in overlapping
        ):
            yield box, text


def _paragraphs(lines, *, join_fragments=False):
    groups = []
    for box, line in sorted(lines, key=lambda item: (item[0][1], item[0][0])):
        x0, y0, x1, y1 = box
        height = y1 - y0
        matches = []
        for group in groups:
            left, top, right, bottom = group[-1][0]
            typical_height = max(height, bottom - top)
            gap = y0 - bottom
            if (-0.25 * typical_height <= gap <= 1.5 * typical_height
                    and abs(x0 - left) <= 2 * typical_height
                    and min(x1, right) > max(x0, left)):
                matches.append((abs(gap), abs(x0 - left), group))
        if matches:
            min(matches, key=lambda match: match[:2])[2].append((box, line))
        else:
            groups.append([(box, line)])
    paragraphs = [group for group in groups if len(group) >= 2]
    if join_fragments:
        # Det can split a label and its value into separate boxes on one row.
        for group in groups:
            if len(group) != 1:
                continue
            fragment, = group
            x0, y0, x1, y1 = fragment[0]
            for paragraph in paragraphs:
                for (left, top, right, bottom), _ in paragraph:
                    gap = max(x0 - right, left - x1)
                    overlap = min(y1, bottom) - max(y0, top)
                    if (0 <= gap <= max(y1 - y0, bottom - top)
                            and overlap > 0.5 * max(y1 - y0, bottom - top)):
                        paragraph.append(fragment)
                        group.clear()
                        break
                else:
                    continue
                break
    return paragraphs + [group for group in groups if len(group) == 1]


def _has_table_columns(html):
    if not html:
        return False
    balanced_rows = populated_rows = 0
    for row in BeautifulSoup(html, 'html.parser').find_all('tr'):
        lengths = sorted((len(''.join(cell.get_text().split()))
                          for cell in row.find_all(['td', 'th'], recursive=False)), reverse=True)
        if len(lengths) >= 2 and lengths[1] and 4 * lengths[1] >= lengths[0]:
            balanced_rows += 1
        # A wide description column can dominate a genuine multi-column table.
        if len(lengths) >= 3 and lengths[2] >= 8:
            populated_rows += 1
        if balanced_rows >= 2 or populated_rows >= 3:
            return True
    return False


def _prose_media(layout, lines, width, height):
    """Identify weak media boxes hiding aligned, page-scale runs of prose."""
    text = [_bounds(item['poly']) for item in layout
            if item['category_id'] in (CategoryId.Title, CategoryId.Text)]
    replaced = set()
    for item in layout:
        category = item['category_id']
        if (category not in (CategoryId.ImageBody, CategoryId.TableBody)
                or item.get('score', 1) >= 0.6 or item.get('original_label') not in {'image', 'table'}):
            continue
        region = _bounds(item['poly'])
        rw, rh = region[2] - region[0], region[3] - region[1]
        if rw * rh < 0.25 * width * height or rh < 0.5 * height:
            continue
        long_lines = [box for box, _ in lines
                      if 0 < box[3] - box[1] and box[2] - box[0] >= max(0.45 * rw, 5 * (box[3] - box[1]))
                      and _covered(box, [region]) and not _covered(box, text)]
        if len(long_lines) < 12:
            continue
        for anchor in long_lines:
            aligned = [box for box in long_lines
                       if abs(box[0] - anchor[0]) <= 2 * (anchor[3] - anchor[1])]
            if len(aligned) >= 12 and max(b[3] for b in aligned) - min(b[1] for b in aligned) >= 0.3 * rh:
                if category == CategoryId.TableBody and (item.get('latex') or _has_table_columns(item.get('html'))):
                    break
                replaced.add(id(item))
                break
    return replaced


def _reading_order(box, anchors, text_anchors=()):
    if not anchors:
        return None
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    neighbors = [
        (bounds, order) for bounds, order in text_anchors
        if min(y1, bounds[3]) > max(y0, bounds[1])
    ]
    if neighbors and all(right < x0 or left > x1 for (left, _, right, _), _ in neighbors):
        # A recovered column may have no text anchors of its own. Use local
        # geometry to place it relative to the adjacent column, then map that
        # position back to the original model order.
        slot = len(neighbors)
        indices = xycut_plus_sort([bounds for bounds, _ in neighbors] + [box], direction="horizontal")
        position = indices.index(slot)
        before = [neighbors[i][1] for i in indices[:position]]
        after = [neighbors[i][1] for i in indices[position + 1:]]
        if before and not after:
            return float(max(before)) + 0.5
        if after and not before and min(after) > 0:
            return float(min(after)) - 0.5
    (_, top, _, bottom), order = min(
        anchors, key=lambda item: (
            max(item[0][0] - cx, cx - item[0][2], 0),
            abs(cy - (item[0][1] + item[0][3]) / 2),
        )
    )
    delta = cy - (top + bottom) / 2
    return max(0.0, float(order) + delta / (2 * (abs(delta) + max(1, bottom - top))))


def _between_text_blocks(box, text_regions):
    x0, y0, x1, y1 = box
    height = y1 - y0
    above = below = False
    for left, top, right, bottom in text_regions:
        if min(x1, right) - max(x0, left) <= (x1 - x0) * 0.5:
            continue
        above |= -height / 2 <= y0 - bottom <= height
        below |= -height / 2 <= top - y1 <= height
        if above and below:
            return True
    return False


def _has_foreground_ink(image, box):
    """Reject very pale bleed-through only on otherwise unowned OCR crops."""
    x0, y0, x1, y1 = box
    crop = image[max(0, int(y0)):min(image.shape[0], int(y1)),
                 max(0, int(x0)):min(image.shape[1], int(x1)), :3]
    if not crop.size:
        return False
    gray = crop.astype(np.uint16).sum(axis=2) // 3
    background = np.percentile(gray, 90, method='higher')
    return background < 200 or np.count_nonzero(gray <= min(180, background - 60)) * 100 >= gray.size


def _between_layout_blocks(box, text_regions, media_regions):
    x0, y0, x1, y1 = box
    height = y1 - y0
    above = below = text_neighbor = False
    for is_text, regions in ((True, text_regions), (False, media_regions)):
        for left, top, right, bottom in regions:
            if min(x1, right) - max(x0, left) <= (x1 - x0) * .5:
                continue
            a = -height / 2 <= y0 - bottom <= height
            b = -height / 2 <= top - y1 <= height
            above |= a
            below |= b
            text_neighbor |= is_text and (a or b)
    return above and below and text_neighbor


def recover_layout_text(pages, pdf_pages, scales, model_manager, ocr_config, image_ocr_enable=False):
    scanned_pages = []
    image_ocr = []
    for page, pdf_page, scale in zip(pages, pdf_pages, scales):
        rule_layout = "_docvortex_layout" in pdf_page
        if rule_layout and not image_ocr_enable:
            continue
        layout = page["layout_res"]
        replaced = []
        needs_ocr = (page["ocr_enable"] or ocr_config.get("use_det_mode") == "ocr"
                     or pdf_page.get("rotate_label") in ("90", "180", "270"))
        height, width = page["np_img"].shape[:2]
        figures = []
        for item in layout:
            if item["category_id"] != CategoryId.ImageBody or item.get("original_label") == "seal":
                continue
            x0, y0, x1, y1 = _bounds(item["poly"])
            # A page-sized image detection cannot establish ownership of body text.
            if x1 - x0 >= 0.9 * width and y1 - y0 >= 0.9 * height:
                continue
            figures.append((item, (x0, y0, x1, y1)))
        if rule_layout and not figures:
            continue
        if needs_ocr:
            image = cv2.cvtColor(page["np_img"], cv2.COLOR_RGB2BGR)
            model = model_manager.get_atom_model(
                atom_model_name=AtomicModel.OCR, lang=page["lang"], ocr_config=ocr_config,
            )
            boxes, _ = model.det_batch_predict([image], 1)[0]
            # Keep detector lines separate in dense scans.
            lines = [] if boxes is None else [(_bounds(box.flatten()), box) for box in boxes]
            if not rule_layout:
                if page['ocr_enable'] and not pdf_page.get('blocks'):
                    replaced_ids = _prose_media(layout, lines, width, height)
                    if replaced_ids:
                        replaced = [(index, item) for index, item in enumerate(layout) if id(item) in replaced_ids]
                        layout[:] = [item for item in layout if id(item) not in replaced_ids]
                        figures = [(item, box) for item, box in figures if id(item) not in replaced_ids]
        else:
            lines = list(_native_lines(pdf_page, scale))

        # Image-only table fallbacks have no text to duplicate.
        regions = [_bounds(item["poly"]) for item in layout
                   if item["category_id"] != CategoryId.ImageBody
                   and not (needs_ocr and item["category_id"] == CategoryId.TableBody
                            and not (item.get("html") or item.get("latex") or item.get("disabled_mode")))]
        missing = [(box, line) for box, line in lines
                   if box[2] > box[0] and box[3] > box[1] and not _covered(box, regions)
                   and (not needs_ocr or not _conflicts_with_recognized(box, layout))]
        boundary_boxes = set()
        if not needs_ocr and not rule_layout:
            tables = [(_bounds(item["poly"]), item) for item in layout
                      if item["category_id"] == CategoryId.TableBody]
            if tables:
                non_table_regions = [_bounds(item["poly"]) for item in layout
                                     if item["category_id"] not in (CategoryId.TableBody, CategoryId.ImageBody)]
                boundary_lines = list(_native_table_boundary_lines(lines, non_table_regions, tables))
                missing.extend(boundary_lines)
                boundary_boxes.update(box for box, _ in boundary_lines)
        text_regions = [_bounds(item["poly"]) for item in layout
                        if item["category_id"] in (CategoryId.Title, CategoryId.Text)]
        for figure, bounds in sorted(figures, key=lambda f: (
            (f[1][2] - f[1][0]) * (f[1][3] - f[1][1])
        )):
            owned = [(box, line) for box, line in missing if _covered(box, [bounds])
                     and not _between_text_blocks(box, text_regions)]
            if owned:
                owned_ids = {id(line) for _, line in owned}
                missing = [(box, line) for box, line in missing if id(line) not in owned_ids]
            if not image_ocr_enable:
                continue
            owned.sort(key=lambda item: (item[0][1], item[0][0]))
            if needs_ocr:
                spans = get_ocr_result_list(
                    [line for _, line in owned], (0, 0, 0, 0, width, height, width, height),
                    True, image, page["lang"], "text",
                ) if owned else []
            elif owned:
                spans = [
                    {"category_id": CategoryId.OcrText, "poly": _poly(box), "text": line}
                    for box, line in owned
                ]
            else:
                x0, y0, x1, y1 = bounds
                x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(width, int(x1)), min(height, int(y1))
                if x1 <= x0 or y1 <= y0:
                    continue
                crop = cv2.cvtColor(page["np_img"][y0:y1, x0:x1], cv2.COLOR_RGB2BGR)
                model = model_manager.get_atom_model(
                    atom_model_name=AtomicModel.OCR, lang=page["lang"], ocr_config=ocr_config,
                )
                boxes, _ = model.det_batch_predict([crop], 1)[0]
                spans = get_ocr_result_list(
                    sorted(boxes, key=lambda box: (box[0][1], box[0][0])),
                    (0, 0, x0, y0, x1, y1, x1-x0, y1-y0), True, crop, page["lang"], "text",
                ) if boxes is not None and len(boxes) else []
            if spans:
                image_ocr.append((figure, spans))
        if rule_layout:
            continue
        if needs_ocr:
            h, w = image.shape[:2]
            crops = [line for box, line in missing if _has_foreground_ink(image, box)]
            spans = get_ocr_result_list(
                crops, (0, 0, 0, 0, w, h, w, h), True, image, page["lang"], "text",
            )
            for span in spans:
                span["pending_layout_recovery"] = True
            layout.extend(spans)
            additions = {id(span) for span in spans} if replaced else set()
            scanned_pages.append((page, lines, replaced, additions))
        else:
            spans = [
                {"category_id": CategoryId.OcrText, "poly": _poly(box), "score": 1.0,
                 "text": text, "docvortex_native_text": True, "original_label": "text"}
                for box, text in missing
            ]
            layout.extend(_recovered_paragraphs(layout, spans, boundary_boxes=boundary_boxes))
    return scanned_pages, image_ocr


def _recovered_paragraphs(layout, spans, *, join_fragments=False, boundary_boxes=()):
    anchors = [(_bounds(item["poly"]), item["original_order"]) for item in layout
               if item["category_id"] not in (CategoryId.OcrText, CategoryId.Abandon)
               and item.get("original_order") is not None and item["original_order"] >= 0]
    text_anchors = [(_bounds(item["poly"]), item["original_order"]) for item in layout
                    if item["category_id"] == CategoryId.Text
                    and item.get("original_order") is not None and item["original_order"] >= 0]
    text_regions = [_bounds(item["poly"]) for item in layout
                    if item["category_id"] in (CategoryId.Title, CategoryId.Text)]
    media_regions = [_bounds(item["poly"]) for item in layout
                     if item["category_id"] in (CategoryId.ImageBody, CategoryId.TableBody)]
    groups = _paragraphs([(_bounds(span["poly"]), span) for span in spans],
                         join_fragments=join_fragments)
    paragraphs = []
    for group in groups:
        boxes, lines = zip(*group)
        box = (min(b[0] for b in boxes), min(b[1] for b in boxes),
               max(b[2] for b in boxes), max(b[3] for b in boxes))
        paragraphs.append((box, lines))
        if len(lines) > 1:
            text_regions.append(box)
    additions = []
    for box, lines in paragraphs:
        order = _reading_order(box, anchors, text_anchors)
        unassigned = (len(lines) == 1 and box not in boundary_boxes
                      and not _between_layout_blocks(box, text_regions, media_regions))
        if not unassigned:
            additions.append({"category_id": CategoryId.Text, "poly": _poly(box), "score": 1.0,
                              "original_label": "text", "original_order": order})
        for span in lines:
            span["original_order"] = order
            span["unassigned_text" if unassigned else "layout_recovered_text"] = True
            additions.append(span)
    return additions


def recover_unread_body_lines(scanned_pages, recognize, ocr_config):
    pending = []
    for page, lines, replaced, additions in scanned_pages:
        layout = page["layout_res"]
        rejected = []
        confirmed = 0
        for index, item in replaced:
            bounds = _bounds(item['poly'])
            recognized = sum(candidate['category_id'] == CategoryId.OcrText
                             and id(candidate) in additions and bool(candidate.get('text', '').strip())
                             and _covered(_bounds(candidate['poly']), [bounds]) for candidate in layout)
            if recognized < 6:
                layout.insert(index - confirmed, item)
                rejected.append(bounds)
            else:
                confirmed += 1
        if rejected:
            layout[:] = [item for item in layout if id(item) not in additions
                         or not _covered(_bounds(item['poly']), rejected)]
        # Form regions only once the recognizer has confirmed the line boxes.
        recognized_lines = []
        existing = []
        for item in layout:
            if not item.pop("pending_layout_recovery", False):
                existing.append(item)
            elif item["category_id"] == CategoryId.OcrText and item.get("text", "").strip():
                recognized_lines.append(item)
        recovered = _recovered_paragraphs(existing, recognized_lines, join_fragments=True)
        layout[:] = existing + recovered
        if confirmed:
            _attach_recovered_row_fragments(layout, {id(item) for item in recovered})
        read = [_bounds(item["poly"]) for item in layout
                if item["category_id"] == CategoryId.OcrText
                and not item.get("unassigned_text") and item.get("text", "").strip()]
        owners = [(item, _bounds(item["poly"])) for item in page["ocr_res_list"]
                  if item["category_id"] == CategoryId.Text]
        protected = [_bounds(item["poly"]) for item in layout
                     if item["category_id"] not in (CategoryId.Text, CategoryId.ImageBody,
                                                    CategoryId.OcrText, CategoryId.LowScoreText)]
        by_owner = {}
        for box, points in lines:
            if (_covered(box, protected) or _covered(box, read)
                    or _conflicts_with_recognized(box, layout)):
                continue
            # A full-page line may include a fragment already read by the crop.
            if any(_covered(other, [box]) for other in read):
                continue
            for i, (_, (x0, y0, x1, y1)) in enumerate(owners):
                if x0 <= box[0] < box[2] <= x1 and y0 <= box[1] < box[3] <= y1:
                    by_owner.setdefault(i, []).append(points)
                    break

        if not by_owner:
            continue
        image = cv2.cvtColor(page["np_img"], cv2.COLOR_RGB2BGR)
        height, width = image.shape[:2]
        spans = []
        for i, boxes in by_owner.items():
            owner, _ = owners[i]
            spans.extend(get_ocr_result_list(
                boxes, (0, 0, 0, 0, width, height, width, height), True, image, page["lang"],
                owner.get("original_label", "text"), owner.get("original_order"),
            ))
        for span in spans:
            span["layout_recovered_text"] = True
        if spans:
            pending.append((layout, spans))

    if pending:
        recognize([spans for _, spans in pending], ocr_config)
        for layout, spans in pending:
            layout.extend(span for span in spans
                          if span["category_id"] == CategoryId.OcrText and span["text"].strip())


def _attach_recovered_row_fragments(layout, additions):
    bodies = [(item, _bounds(item['poly'])) for item in layout
              if id(item) in additions and item['category_id'] == CategoryId.Text]
    anchors = [(item, _bounds(item['poly'])) for item in layout
               if id(item) in additions and item.get('layout_recovered_text')
               and item['category_id'] == CategoryId.OcrText and item.get('text', '').strip()]
    for item in layout:
        if (id(item) not in additions or not item.get('unassigned_text')
                or item['category_id'] != CategoryId.OcrText
                or item['score'] < 0.9 or not item.get('text', '').strip()):
            continue
        x0, y0, x1, y1 = _bounds(item['poly'])
        owners = [body for body, (l, t, r, b) in bodies if l <= x0 < x1 <= r and t <= y0 < y1 <= b
                  and any(span.get('original_order') == body.get('original_order')
                          and l <= a < c <= r and t <= u < v <= b
                          and 0 <= max(x0 - c, a - x1) <= 1.5 * max(y1 - y0, v - u)
                          and min(y1, v) - max(y0, u) >= 0.7 * max(y1 - y0, v - u)
                          for span, (a, u, c, v) in anchors)]
        if len(owners) == 1:
            item.pop('unassigned_text')
            item['layout_recovered_text'] = True
            item['original_order'] = owners[0].get('original_order')
