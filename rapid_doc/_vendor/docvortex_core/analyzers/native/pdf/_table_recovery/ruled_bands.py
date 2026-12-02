"""以贯穿全表的列间留白和横线带内的交错基线恢复单条记录。"""

from __future__ import annotations

import math
import re
import statistics
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from typing import Any

from .candidate import GridCellSpec, build_candidate
from .contracts import NativeTableCandidate, NativeTableInput, NativeTableText, NativeTableTextRow
from .geometry import normalize_angle, table_local_size
from .sparse_common import _local_rules, cluster_members


def find_persistent_glyph_corridors(
    text: NativeTableText, width: float, units: Sequence[Sequence[NativeTableTextRow]]
) -> tuple[tuple[tuple[float, float], ...], tuple[float, ...]]:
    """用全表投影寻找无字形列缝，并按逐行间距及正文单元的双侧占用验证。"""
    minimum_support = max(3, math.ceil(0.60 * len(units)))
    if len(units) < minimum_support or not text.glyphs:
        return (), ()
    em = text.median_glyph_height
    glyphs = {g.glyph_id: g for g in text.glyphs}
    word_spaces = []
    row_edges = []
    for row in text.rows:
        boxes = sorted((glyphs[i].bbox[0], glyphs[i].bbox[2]) for i in row.glyph_ids)
        word_spaces.extend(
            gap for (_, end), (start, _) in zip(boxes, boxes[1:]) if max(0.6, 0.20 * em) < (gap := start - end) <= 0.50 * em
        )
        row_edges.append(([start for start, _ in boxes], sorted(end for _, end in boxes)))
    space = statistics.median(word_spaces) if word_spaces else 0.28 * em
    min_width = max(0.55 * em, text.median_glyph_width, 2 * space)
    min_row_gap = max(0.65 * em, 1.2 * text.median_glyph_width, 2.3 * space)
    extents = [(min(r.bbox[0] for r in unit), max(r.bbox[2] for r in unit)) for unit in units if unit]

    intervals = sorted((g.bbox[0], g.bbox[2]) for g in text.glyphs)
    left = intervals[0][1]
    corridors = []
    for right, end in intervals[1:]:
        if 0 < left < right < width and right - left >= min_width:
            if sum(lo < left and hi > right for lo, hi in extents) >= minimum_support:
                # 整表投影已保证缝内无字形，分别查两侧最近边缘可兼容同一行的嵌套框。
                for starts, ends in row_edges:
                    i = bisect_left(starts, right)
                    j = bisect_right(ends, left)
                    if j and i < len(starts) and starts[i] - ends[j - 1] < min_row_gap:
                        break
                else:
                    corridors.append((left, right))
        left = max(left, end)
    return tuple(corridors), tuple((a + b) / 2 for a, b in corridors)


def rows_interleave(a: NativeTableTextRow, b: NativeTableTextRow, occupancies: dict[int, set[int]], em: float) -> bool:
    """两条基线仅在列互斥且垂直字框显著交叠时证明内容交错。"""
    return min(a.bbox[3], b.bbox[3]) - max(a.bbox[1], b.bbox[1]) >= 0.20 * em and occupancies[a.row_index].isdisjoint(
        occupancies[b.row_index]
    )


def _connected_band(rows: list[NativeTableTextRow], occupancies: dict[int, set[int]], em: float) -> bool:
    """从首行沿错列交叠扩展，拒绝同一物理带中相互独立的记录。"""
    pending = [rows[0]]
    remaining = {r.row_index: r for r in rows[1:]}
    while pending and remaining:
        current = pending.pop()
        neighbors = [i for i, r in remaining.items() if rows_interleave(current, r, occupancies, em)]
        pending.extend(remaining.pop(i) for i in neighbors)
    return not remaining


def _band_edges(
    table_input: NativeTableInput, text: NativeTableText, width: float, height: float
) -> tuple[list[float], int, bool]:
    """仅采纳内部横线完整且无竖线的行带，容忍版面模型框裁掉或略微扩出外框线。"""
    em = text.median_glyph_height
    tolerance = max(0.6, 0.12 * em)
    rules = _local_rules(table_input, width, height)
    if any(r.orientation == "vertical" and tolerance < r.coordinate < width - tolerance for r in rules):
        return [], 0, False
    horizontal = [r for r in rules if r.orientation == "horizontal"]
    full = [r.coordinate for r in horizontal if r.end - r.start >= 0.90 * width]
    rails = [y for y, _ in cluster_members(full, tolerance)]
    if len(rails) < 3:
        return [], 0, False
    partial = [r for r in horizontal if r.end - r.start < 0.90 * width]
    if any(min(abs(r.coordinate - y) for y in rails) > tolerance for r in partial):
        return [], 0, False
    outer_tolerance = max(3.0, 1.0 * em)
    trailing = [row for row in text.rows if (row.bbox[1] + row.bbox[3]) / 2 > rails[-1]]
    if trailing:
        if any(row.bbox[1] < rails[-1] - 0.5 for row in trailing):
            return [], 0, False
        internal_end = rails
        clipped_bottom = True
    else:
        if abs(height - rails[-1]) > outer_tolerance:
            return [], 0, False
        internal_end = rails[:-1]
        clipped_bottom = False
    header = [row for row in text.rows if (row.bbox[1] + row.bbox[3]) / 2 < rails[0]]
    if header:
        if len(header) > 2 or any(row.bbox[3] > rails[0] + 0.5 for row in header):
            return [], 0, False
        edges, first_body = [0.0, *internal_end, height], 1
    else:
        if abs(rails[0]) > outer_tolerance:
            return [], 0, False
        edges, first_body = [0.0, *internal_end[1:], height], 0
    if len(edges) - 1 - first_body < 3:
        return [], 0, False
    return edges, first_body, clipped_bottom


def ruled_candidate_misses_columns(
    table_input: NativeTableInput, text: NativeTableText, candidate: NativeTableCandidate,
) -> bool:
    """Validate a text-only grid against repeated independent ruled records."""
    if candidate.source != "sparse_hybrid" or "evidence=text_network" not in candidate.issues:
        return False
    width, height = table_local_size(table_input.table_bbox, normalize_angle(table_input.angle))
    edges, first_body, _ = _band_edges(table_input, text, width, height)
    if not edges or any(cell.colspan != 1 or cell.rowspan != 1 for cell in candidate.cells):
        return False
    units = [[] for _ in edges[1:]]
    for row in text.rows:
        center = (row.bbox[1] + row.bbox[3]) / 2
        if not edges[0] <= center < edges[-1]:
            return False
        units[bisect_right(edges, center) - 1].append(row)
    if not all(len(unit) == 1 for unit in units[first_body:]):
        return False
    corridors, _ = find_persistent_glyph_corridors(text, width, units[first_body:])
    tolerance = max(0.15, 0.03 * text.median_glyph_width)
    return any(
        cell.bbox[0] + tolerance < left and right < cell.bbox[2] - tolerance
        for cell in candidate.cells if cell.row == 0
        for left, right in corridors
    )


def build_ruled_interleaved_band_candidate(
    table_input: NativeTableInput, text: NativeTableText, diagnostics: dict[str, Any] | None = None
) -> NativeTableCandidate | None:
    """以物理横带和共通列缝落格，逐带验证单条交错记录与唯一字符归属。"""
    record = diagnostics if diagnostics is not None else {}
    record.update(source="sparse_multiline", evidence="ruled_interleaved_bands", first_rejection_gate="physical_bands")
    width, height = table_local_size(table_input.table_bbox, normalize_angle(table_input.angle))
    edges, first_body, clipped_bottom = _band_edges(table_input, text, width, height)
    if not edges:
        return None
    em = text.median_glyph_height
    bands: list[list[NativeTableTextRow]] = [[] for _ in edges[1:]]
    for row in text.rows:
        center = (row.bbox[1] + row.bbox[3]) / 2
        if not edges[0] <= center < edges[-1] or row.bbox[3] - row.bbox[1] > 3 * em:
            return None
        bands[bisect_right(edges, center) - 1].append(row)
    if not all(bands):
        return None
    for g in text.glyphs:
        i = bisect_right(edges, g.bbox[1] + 0.15 * em, lo=1)
        if i < len(edges) - 1 and edges[i] < g.bbox[3] - 0.15 * em:
            return None
    body = bands[first_body:]
    heights = [b - a for a, b in zip(edges[first_body:], edges[first_body + 1 :])]
    # 顶线下的首个单行带可能是窄表头；相邻正文带仍须保持相近的高度。
    if not first_body and len(body[0]) == 1:
        heights = heights[1:]
    if not heights or max(heights) > 3 * min(heights):
        return None
    if clipped_bottom:
        bounded_heights = heights[:-1]
        if not bounded_heights:
            return None
        median_bounded = statistics.median(bounded_heights)
        if not 0.50 * median_bounded <= heights[-1] <= 1.60 * median_bounded:
            return None

    record["first_rejection_gate"] = "column_corridors"
    corridors, cuts = find_persistent_glyph_corridors(text, width, body)
    cols = len(cuts) + 1
    if not 3 <= cols <= 20:
        return None
    tracks = (0.0, *cuts, width)
    occupancies: dict[int, set[int]] = {r.row_index: set() for r in text.rows}
    for glyph in text.glyphs:
        col = bisect_right(cuts, (glyph.bbox[0] + glyph.bbox[2]) / 2)
        occupancies[glyph.visual_row].add(col)
    occupied = [set().union(*(occupancies[row.row_index] for row in band)) for band in bands]
    support = max(3, math.ceil(0.60 * len(body)))
    if any(sum(col in occ for occ in occupied[first_body:]) < support for col in range(cols)):
        return None
    if first_body and len(occupied[0]) < max(3, math.ceil(0.80 * cols)):
        return None

    record["first_rejection_gate"] = "interleaved_records"
    if sum(len(band) >= 2 for band in body) < support or not all(_connected_band(band, occupancies, em) for band in body):
        return None
    return _build_verified_candidate(text, edges, tracks, "ruled_interleaved_bands", record, corridors)


def build_paired_sparse_candidate(
    table_input: NativeTableInput, text: NativeTableText,
) -> NativeTableCandidate | None:
    """Keep alternating bracketed measurements with their numbered records."""
    width, height = table_local_size(table_input.table_bbox, normalize_angle(table_input.angle))
    em = text.median_glyph_height
    tolerance = max(0.6, 0.12 * em)
    rules = _local_rules(table_input, width, height)
    vertical = [
        r for r in rules if r.orientation == "vertical" and tolerance < r.coordinate < width - tolerance
    ]
    if any(r.start > tolerance or r.end < height - tolerance for r in vertical):
        return None
    horizontal = [r for r in rules if r.orientation == "horizontal"]
    rails = [y for y, _ in cluster_members(
        [r.coordinate for r in horizontal if r.end - r.start >= 0.90 * width], tolerance,
    )]
    if (
        len(rails) != 3
        or rails[0] > max(1.0, 0.15 * em)
        or height - rails[2] > max(1.0, 0.15 * em)
        or any(all(abs(r.coordinate - y) > tolerance for y in rails) for r in horizontal)
    ):
        return None
    split = bisect_left([(r.bbox[1] + r.bbox[3]) / 2 for r in text.rows], rails[1])
    body = text.rows[split:]
    if (
        split != 1 or len(body) < 6 or len(body) % 2
        or text.rows[0].bbox[3] > rails[1] + 0.25 or body[0].bbox[1] < rails[1] - 0.25
        or any(a.bbox[3] > b.bbox[1] for a, b in zip(body, body[1:]))
    ):
        return None
    corridors, cuts = find_persistent_glyph_corridors(text, width, list(zip(body[::2], body[1::2])))
    cols = len(cuts) + 1
    if not 4 <= cols <= 20:
        return None
    if vertical:
        physical = [x for x, _ in cluster_members([r.coordinate for r in vertical], tolerance)]
        if len(physical) != len(corridors) or not all(
            lo - 0.25 <= x <= hi + 0.25 for x, (lo, hi) in zip(physical, corridors)
        ):
            return None
        cuts = tuple(physical)
    tracks = (0.0, *cuts, width)

    def slots(row):
        result = {}
        for token in row.tokens:
            left, _, right, _ = token.bbox
            index = bisect_right(cuts, (left + right) / 2)
            if index in result or left < tracks[index] - 0.25 or right > tracks[index + 1] + 0.25:
                return {}
            result[index] = token.text
        return result

    keys = set()
    inner = set(slots(body[1]))
    if len(inner) < 2 or 0 in inner or cols - 1 in inner:
        return None
    for first, second in zip(body[::2], body[1::2]):
        main, extra = slots(first), slots(second)
        if (
            len(main) != cols or set(extra) != inner
            or not re.fullmatch(r"[0-9]+(?:\.\d+)?", main[0]) or main[0] in keys
            or not any(ch.isalpha() for ch in main[cols - 1])
            or not all(re.fullmatch(r"\([\d\s.±+−–-]+\)", value) for value in extra.values())
        ):
            return None
        keys.add(main[0])
    edges = [0.0, rails[1], *((a.bbox[3] + b.bbox[1]) / 2 for a, b in zip(body[1:-1:2], body[2::2])), height]
    return _build_verified_candidate(text, edges, tracks, "paired_sparse_rows", {}, corridors)


def _build_verified_candidate(text, edges, tracks, evidence, record, corridors):
    cols = len(tracks) - 1
    specs = tuple(
        GridCellSpec(row, col, 1, 1, (left, top, right, bottom))
        for row, (top, bottom) in enumerate(zip(edges, edges[1:]))
        for col, (left, right) in enumerate(zip(tracks, tracks[1:]))
    )
    record["first_rejection_gate"] = "verified_integrity"
    candidate = build_candidate(
        source="sparse_multiline",
        rows=len(edges) - 1,
        cols=cols,
        specs=specs,
        text=text,
        structure_support=1.0,
        row_stability=1.0,
        column_stability=1.0,
        issues=(f"evidence={evidence}", f"corridors={len(corridors)}"),
        require_atomic_tokens=False,
        use_grid_index=True,
        diagnostics=record,
    )
    if (
        candidate is None
        or candidate.text_capture != 1.0
        or candidate.order_consistency != 1.0
        or candidate.score < 0.98
        or record.get("ambiguous_glyph_ratio", 1.0) != 0.0
    ):
        return None
    sources = [i for cell in candidate.cells for i in cell.source_char_indices]
    if not len(sources) == len(set(sources)) == len(text.glyphs):
        return None
    record.update(first_rejection_gate=None, corridors=corridors, grid={"rows": len(edges) - 1, "cols": cols})
    return candidate
