"""Verify OCR spans crossing independent table cells by rereading their crops."""
from collections import Counter, defaultdict
from html import unescape

import numpy as np
from loguru import logger


def rectangular_boxes(boxes):
    boxes = np.asarray(boxes, dtype=float)
    if boxes.size == 0:
        return np.empty((0, 4), dtype=float)
    points = boxes.reshape(len(boxes), -1, 2)
    return np.concatenate((points.min(axis=1), points.max(axis=1)), axis=1)


def _axis_candidates(rects, logical, text_boxes, texts, owners, axis, token_limit, rules):
    # X is the column axis, Y is the row axis.
    slot, other = (2, 0) if axis == 0 else (0, 2)
    independent = (logical[:, 0] == logical[:, 1]) & (logical[:, 2] == logical[:, 3])
    indices = np.flatnonzero(independent & np.all(rects[:, 2:] > rects[:, :2], axis=1))
    if len(indices) < 2:
        return []
    grouped = defaultdict(list)
    for i in indices:
        grouped[logical[i, slot]].append(i)
    bands = {k: np.median(rects[ids][:, [axis, axis + 2]], axis=0) for k, ids in grouped.items()}
    size = np.median([end - start for start, end in bands.values()])
    if size <= 0:
        return []

    supports = defaultdict(set)
    for i, cells in owners.items():
        if i >= token_limit or len(cells) != 1 or not texts[i].strip():
            continue
        cell = cells[0]
        if cell < 0 or cell >= len(logical) or not independent[cell] or logical[cell, slot] not in bands:
            continue
        box = text_boxes[i]
        start, end = bands[logical[cell, slot]]
        if box[axis + 2] - box[axis] <= 1.5 * size and start < (box[axis] + box[axis + 2]) / 2 < end:
            supports[logical[cell, slot]].add(logical[cell, other])

    occupancy = defaultdict(set)
    for i, destinations in owners.items():
        for cell in destinations:
            occupancy[cell].add(i)

    plans = []
    independent_ids = set(indices)
    for i, box in enumerate(text_boxes[:token_limit]):
        current = owners.get(i, ())
        if len(current) != 1 or box[axis + 2] - box[axis] < 1.6 * size or not texts[i].strip():
            continue
        owner = current[0]
        if owner not in independent_ids or np.any(box[2:] <= box[:2]):
            continue
        track = logical[owner, other]
        cross = 1 - axis
        track_cells = indices[logical[indices, other] == track]
        track_rect = np.median(rects[track_cells][:, [cross, cross + 2]], axis=0)
        overlap = min(track_rect[1], box[cross + 2]) - max(track_rect[0], box[cross])
        if overlap < .8 * (box[cross + 2] - box[cross]):
            continue
        cells = sorted(
            (j for j in track_cells
             if box[axis] < np.mean(bands[logical[j, slot]]) < box[axis + 2]),
            key=lambda j: logical[j, slot],
        )
        slots = [logical[j, slot] for j in cells]
        if owner not in cells or len(cells) < 2 or any(b != a + 1 for a, b in zip(slots, slots[1:])):
            continue
        if any(occupancy[j] - {i} for j in cells):
            continue
        centers = [np.mean(bands[k]) for k in slots]
        inner_cuts = []
        for a, b, left, right in zip(slots, slots[1:], centers, centers[1:]):
            edge = (bands[a][1] + bands[b][0]) / 2
            line = rules(axis, edge, box)
            if line is not None:
                inner_cuts.append(line)
            elif (supports[a] & supports[b]) - {track}:
                inner_cuts.append((left + right) / 2)
            else:
                break
        if len(inner_cuts) + 1 != len(cells):
            continue
        cuts = [max(box[axis], bands[slots[0]][0]), *inner_cuts,
                min(box[axis + 2], bands[slots[-1]][1])]
        if any(b - a < 2 for a, b in zip(cuts, cuts[1:])):
            continue
        crops = np.tile(box, (len(cells), 1))
        crops[:, axis], crops[:, axis + 2] = cuts[:-1], cuts[1:]
        plans.append((i, cells, crops))
    return plans


def reread_cross_cell(image, rects, logical, boxes, texts, owners, ocr_engine, *,
                      protected_token_count=0):
    """Return verified replacements keyed by the original OCR token index."""
    if ocr_engine is None or len(rects) < 2 or not len(texts):
        return {}
    rects = rectangular_boxes(rects)
    logical = np.asarray(logical)
    if logical.shape != (len(rects), 4):
        return {}
    boxes = rectangular_boxes(boxes)
    if len(boxes) != len(texts) or not np.isfinite(rects).all() or not np.isfinite(boxes).all():
        return {}
    line_segments = None
    heights = boxes[:, 3] - boxes[:, 1]
    em = max(2., float(np.median(heights)))

    def rule_at(axis, edge, box):
        nonlocal line_segments
        if line_segments is None:
            from ..table_evidence import _raster_lines
            line_segments = tuple(_raster_lines(image, em))
        cross = 1 - axis
        tolerance = min(.45 * em, .2 * (box[cross + 2] - box[cross]))
        return next((pos for direction, pos, lo, hi in line_segments
                     if direction == axis and abs(pos - edge) <= tolerance
                     and box[axis] < pos < box[axis + 2]
                     and lo <= box[cross] + tolerance and hi >= box[cross + 2] - tolerance), None)

    limit = max(0, len(texts) - protected_token_count)
    plans = [plan for axis in (0, 1) for plan in _axis_candidates(
        rects, logical, boxes, texts, owners, axis, limit, rule_at
    )]
    cell_counts = Counter(cell for _, cells, _ in plans for cell in cells)
    token_counts = Counter(i for i, _, _ in plans)
    batches, requests = [], []
    bounds = np.array([image.shape[1], image.shape[0]] * 2)
    for i, cells, crops in plans:
        if token_counts[i] > 1 or any(cell_counts[cell] > 1 for cell in cells):
            continue
        pixels = np.rint(crops).astype(int).clip(0, bounds)
        if np.any(pixels[:, 2:] <= pixels[:, :2]):
            continue
        batches.extend(image[y:b, x:r] for x, y, r, b in pixels)
        requests.append((i, cells, pixels))
    if not requests:
        return {}
    try:
        result = ocr_engine.ocr(batches, det=False, tqdm_enable=False)
        recognized = result[0] if result else None
    except Exception as exc:
        logger.warning("Table cross-cell recognition failed: {}", exc)
        return {}
    if recognized is None or len(recognized) != len(batches):
        return {}
    verified = {}
    offset = 0
    for i, cells, pixels in requests:
        group = recognized[offset:offset + len(cells)]
        offset += len(cells)
        if any(not text.strip() or not score >= .85 for text, score, *_ in group):
            continue
        # Text matches across whitespace only. Preserve every original character.
        if ''.join(''.join(text.split()) for text, *_ in group) != ''.join(unescape(texts[i]).split()):
            continue
        verified[i] = {cell: (box, text, score)
                       for cell, box, (text, score, *_) in zip(cells, pixels, group)}
    return verified
