"""Grid-guided OCR adapted from LynxTSR's ocr/grid.py. See LICENSE and NOTICE."""
from html import unescape

import cv2
import numpy as np
from loguru import logger

from ....utils import normalize_table_ocr_text
from .grid import order_text


def _ink(grey):
    if not grey.size:
        return np.zeros(grey.shape, dtype=bool)
    counts = np.bincount(grey.ravel(), minlength=256).cumsum()
    middle = np.searchsorted(counts, [(grey.size - 1) // 2, grey.size // 2], side="right")
    background = int(middle.sum() // 2)
    return (grey < background - 40) | (grey > background + 40)


def _pieces(grey, box, edges):
    x0, y0, x1, y1 = box
    height = y1 - y0
    inset = round(0.12 * height)
    line = grey[y0 + inset:y1 - inset, x0:x1]
    free = np.flatnonzero(~_ink(line).any(axis=0)) + x0
    gaps = []
    for edge in edges:
        near = free[(free >= np.floor(edge - 0.35 * height))
                    & (free <= np.ceil(edge + 0.35 * height))]
        if not len(near):
            continue
        left, right = near[near <= edge], near[near >= edge]
        gaps.append((int(left[-1] if len(left) else right[0]),
                     int(right[0] if len(right) else left[-1])))
    if not gaps:
        return []

    pieces = []
    start = x0
    for end, next_start in [*gaps, (x1, x1)]:
        if end - start > 0.15 * height and _ink(line[:, start - x0:end - x0]).any():
            pieces.append((start, y0, end, y1))
        start = max(start, next_start)
    return pieces


def _empty_lines(grey, bounds, text_height):
    height, width = grey.shape
    x0, y0, x1, y1 = map(round, bounds)
    x0, y0 = max(0, x0 + 1), max(0, y0 + 1)
    x1, y1 = min(width, x1 - 1), min(height, y1 - 1)
    if x1 - x0 < 4 or y1 - y0 < 5:
        return
    cell = grey[y0:y1, x0:x1]
    lo, hi, _, _ = cv2.minMaxLoc(cell)
    if hi - lo <= 40:
        return
    ink = _ink(cell)
    ink[ink.mean(axis=1) > 0.7, :] = False
    ink[:, ink.mean(axis=0) > 0.7] = False
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    if count <= 1:
        return
    x, y, w, h, area = stats[1:].T
    touch = (x == 0) | (y == 0) | (x + w == ink.shape[1]) | (y + h == ink.shape[0])
    drop = np.r_[False, (area < 4) | (touch & ((w <= 2) | (h <= 2)))]
    ink[drop[labels]] = False

    rows = np.flatnonzero(ink.any(axis=1))
    if not len(rows):
        return
    for run in np.split(rows, np.flatnonzero(np.diff(rows) > 2) + 1):
        top, bottom = run[0], run[-1] + 1
        cols = np.flatnonzero(ink[top:bottom].any(axis=0))
        left, right = cols[0], cols[-1] + 1
        line_h, line_w = bottom - top, right - left
        if min(line_h, line_w) < 2 or max(line_h, line_w) < 4:
            continue
        if text_height is not None:
            n, _, parts, _ = cv2.connectedComponentsWithStats(
                ink[top:bottom].astype(np.uint8), connectivity=8)
            is_dash = n == 2 and line_w >= 0.6 * text_height
            if parts[1:, 2:4].max() < 0.35 * text_height and not is_dash:
                continue
        pad = max(2, round(0.25 * line_h))
        pad_y = max(5, pad) if line_h < 5 else pad
        yield (max(x0, x0 + left - pad), max(y0, y0 + top - pad_y),
               min(x1, x0 + right + pad), min(y1, y0 + bottom + pad_y))


def _recognize(image, boxes, ocr_engine):
    if not boxes:
        return []
    try:
        result = ocr_engine.ocr([image[y:b, x:r] for x, y, r, b in boxes],
                                det=False, tqdm_enable=False)
    except Exception as exc:
        logger.warning("LynxTSR cell recognition failed: {}", exc)
        return None
    if not result or result[0] is None or len(result[0]) != len(boxes):
        return None
    return [(unescape(normalize_table_ocr_text(text)), score) for text, score, *_ in result[0]]


def _overlaps_placeholder(box, placeholders):
    x0, y0, x1, y1 = box
    return any(min(x1, r) > max(x0, l) and min(y1, b) > max(y0, t)
               for l, t, r, b in placeholders)


def refine_cell_text(image, cells, rows, columns, ocr, ocr_engine, protected_count=0):
    """Reread split spans and ink in empty cells with the active recognizer."""
    if not cells:
        return
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = grey.shape
    row_edges, col_edges = np.asarray(rows[1:-1]), np.asarray(columns[1:-1])
    owners = np.full((len(rows) - 1, len(columns) - 1), -1, dtype=np.int32)
    for i, cell in enumerate(cells):
        r, c = cell["row_nums"], cell["column_nums"]
        owners[r.start:r.stop, c.start:c.stop] = i

    spans = [list(cell["spans"]) for cell in cells]
    points = ocr[0] if ocr is not None else ()
    limit = max(0, len(points) - protected_count)
    split_boxes, plans, heights = [], [], []
    placeholders = []
    for i, group in enumerate(spans):
        for token in group:
            x0, y0, x1, y1 = token["bbox"]
            source = token["line_num"]
            if source >= limit:
                placeholders.append(token["bbox"])
                continue
            h = y1 - y0
            if x1 - x0 >= 0.6 * h:
                heights.append(h)
            if x1 - x0 < 1.2 * h or "$" in token["text"]:
                continue
            box = np.asarray(points[source]).reshape(-1, 2)
            if len(box) == 4 and max(abs(box[0, 1] - box[1, 1]), abs(box[3, 1] - box[2, 1]),
                                     abs(box[0, 0] - box[3, 0]), abs(box[1, 0] - box[2, 0])) > max(1, 0.15 * h):
                continue
            r = np.searchsorted(row_edges, (y0 + y1) / 2, side="right")
            edges = col_edges[(col_edges > x0 + 0.3 * h) & (col_edges < x1 - 0.3 * h)
                              & (owners[r, :-1] != owners[r, 1:])]
            if not len(edges):
                continue
            clipped = (max(0, int(x0)), max(0, int(y0)),
                       min(width, int(np.ceil(x1))), min(height, int(np.ceil(y1))))
            if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
                continue
            pieces = _pieces(grey, clipped, edges)
            destinations = [owners[r, np.searchsorted(col_edges, (p[0] + p[2]) / 2, side="right")]
                            for p in pieces]
            if len(set(destinations)) < 2:
                continue
            start = len(split_boxes)
            split_boxes.extend(pieces)
            plans.append((i, token, destinations, start, len(split_boxes)))

    split_results = _recognize(image, split_boxes, ocr_engine)
    if split_results is not None:
        for i, token, destinations, start, stop in plans:
            group = split_results[start:stop]
            if not all(text and score >= 0.5 for text, score in group):
                continue
            spans[i].remove(token)
            for cell, box, (text, score) in zip(destinations, split_boxes[start:stop], group):
                spans[cell].append(dict(token, bbox=box, text=text, confidence=score))

    text_height = float(np.median(heights)) if len(heights) >= 3 else None
    empty_boxes, destinations = [], []
    for i, cell in enumerate(cells):
        if any(token["text"].strip() for token in spans[i]):
            continue
        for box in _empty_lines(grey, cell["bbox"], text_height):
            if placeholders and _overlaps_placeholder(box, placeholders):
                continue
            empty_boxes.append(box)
            destinations.append(i)
    extra = [[] for _ in cells]
    recognized = _recognize(image, empty_boxes, ocr_engine)
    if recognized is not None:
        for i, box, (text, score) in zip(destinations, empty_boxes, recognized):
            if text and score >= 0.5:
                extra[i].append(dict(bbox=box, text=text))

    for cell, original, recovered in zip(cells, spans, extra):
        cell["spans"] = original
        cell["cell text"] = order_text(original + recovered)
