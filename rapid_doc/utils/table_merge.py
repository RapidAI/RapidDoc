# Copyright (c) Opendatalab. All rights reserved.
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

from bs4 import BeautifulSoup, NavigableString, Tag

from rapid_doc.utils.boxbase import calculate_overlap_area_2_minbox_area_ratio
from rapid_doc.utils.cell_boundary import continues_cell
from rapid_doc.utils.char_utils import full_to_half
from rapid_doc.utils.enum_class import BlockType, SplitFlag
from rapid_doc._vendor.docvortex_core.foundation._text import is_hyphen_at_line_end, resolve_text_line_boundary


CONTINUATION_END_MARKERS = [
    "(续)",
    "(续表)",
    "(续上表)",
    "(continued)",
    "(cont.)",
    "(cont’d)",
    "(cont’d.)",
    "(…continued)",
    "续表",
]

CONTINUATION_INLINE_MARKERS = [
    "(continued)",
]

MAX_HEADER_ROWS = 5


@dataclass
class RowMetrics:
    row_idx: int
    effective_cols: int
    actual_cols: int
    visual_cols: int


@dataclass
class RowSignature:
    effective_cols: int
    colspans: tuple[int, ...]
    rowspans: tuple[int, ...]
    normalized_texts: tuple[str, ...]
    display_texts: tuple[str, ...]

    @property
    def cell_count(self) -> int:
        return len(self.colspans)


@dataclass
class RowScanResult:
    row_effective_cols: list[int]
    row_metrics: list[RowMetrics]
    total_cols: int
    last_nonempty_row_metrics: RowMetrics | None
    tail_occupied: dict[int, set[int]]


@dataclass
class TableMergeState:
    owner_block: dict[str, Any]
    body_span: dict[str, Any]
    soup: Any
    tbody: Any
    rows: list[Any]
    total_cols: int
    front_header_info: list[RowSignature]
    front_first_data_row_metrics: dict[int, RowMetrics]
    last_data_row_metrics: RowMetrics | None
    row_effective_cols: list[int]
    tail_occupied: dict[int, set[int]]
    dirty: bool = False


def _normalize_cell_text(cell) -> str:
    return "".join(full_to_half(cell.get_text()).split())


def _display_cell_text(cell) -> str:
    return full_to_half(cell.get_text().strip())


def _scan_rows(rows, initial_occupied: dict[int, set[int]] | None = None, start_row_idx: int = 0) -> RowScanResult:
    """Scan rows once and cache effective-column metrics.

    initial_occupied stores future-row occupancy relative to the first scanned row
    and preserves rowspans that cross a merge boundary.
    """
    occupied: dict[int, dict[int, bool]] = {}
    max_cols = 0

    for row_offset, cols in (initial_occupied or {}).items():
        if not cols:
            continue
        occupied[row_offset] = {col: True for col in cols}
        max_cols = max(max_cols, max(cols) + 1)

    row_effective_cols: list[int] = []
    row_metrics: list[RowMetrics] = []
    last_nonempty_row_metrics: RowMetrics | None = None

    for local_idx, row in enumerate(rows):
        occupied_row = occupied.setdefault(local_idx, {})
        col_idx = 0
        cells = row.find_all(["td", "th"])
        actual_cols = 0

        for cell in cells:
            while col_idx in occupied_row:
                col_idx += 1

            colspan = int(cell.get("colspan", 1))
            rowspan = int(cell.get("rowspan", 1))
            actual_cols += colspan

            for row_offset in range(rowspan):
                target_idx = local_idx + row_offset
                occupied_target = occupied.setdefault(target_idx, {})
                for col in range(col_idx, col_idx + colspan):
                    occupied_target[col] = True

            col_idx += colspan
            max_cols = max(max_cols, col_idx)

        effective_cols = max(occupied_row.keys()) + 1 if occupied_row else 0
        row_effective_cols.append(effective_cols)
        max_cols = max(max_cols, effective_cols)

        metrics = RowMetrics(
            row_idx=start_row_idx + local_idx,
            effective_cols=effective_cols,
            actual_cols=actual_cols,
            visual_cols=len(cells),
        )
        row_metrics.append(metrics)
        if cells:
            last_nonempty_row_metrics = metrics

    tail_occupied = {
        row_idx - len(rows): set(cols.keys())
        for row_idx, cols in occupied.items()
        if row_idx >= len(rows) and cols
    }

    return RowScanResult(
        row_effective_cols=row_effective_cols,
        row_metrics=row_metrics,
        total_cols=max_cols,
        last_nonempty_row_metrics=last_nonempty_row_metrics,
        tail_occupied=tail_occupied,
    )


def _build_row_signature(row, effective_cols: int) -> RowSignature:
    cells = row.find_all(["td", "th"])
    return RowSignature(
        effective_cols=effective_cols,
        colspans=tuple(int(cell.get("colspan", 1)) for cell in cells),
        rowspans=tuple(int(cell.get("rowspan", 1)) for cell in cells),
        normalized_texts=tuple(_normalize_cell_text(cell) for cell in cells),
        display_texts=tuple(_display_cell_text(cell) for cell in cells),
    )


def _build_front_cache(rows, max_header_rows: int = MAX_HEADER_ROWS) -> tuple[list[RowSignature], dict[int, RowMetrics]]:
    front_limit = min(len(rows), max_header_rows + 1)
    front_rows = rows[:front_limit]
    front_scan = _scan_rows(front_rows)

    front_header_info = [
        _build_row_signature(front_rows[idx], front_scan.row_effective_cols[idx])
        for idx in range(min(len(front_rows), max_header_rows))
    ]
    front_first_data_row_metrics = {
        idx: metrics for idx, metrics in enumerate(front_scan.row_metrics)
    }
    return front_header_info, front_first_data_row_metrics


def _find_table_body_block(table_block):
    """查找 table block 中的主体子块。"""
    for block in table_block["blocks"]:
        if block["type"] == BlockType.TABLE_BODY:
            return block
    return None


def _find_table_body_span(table_block):
    body_block = _find_table_body_block(table_block)
    if body_block and body_block["lines"] and body_block["lines"][0]["spans"]:
        return body_block["lines"][0]["spans"][0]
    return None


def _is_continuation_caption(caption_block) -> bool:
    """判断 caption 文本是否带有续表标记。"""
    from rapid_doc.backend.pipeline.pipeline_middle_json_mkcontent import merge_para_with_text

    caption_text = full_to_half(merge_para_with_text(caption_block).strip()).lower()
    caption_text = caption_text.replace("cont'd", "cont’d")
    for marker in ("续表", "续上表", "continued", "cont.", "cont’d"):
        if caption_text.startswith(marker):
            suffix = caption_text[len(marker):]
            if not marker[0].isascii() or not suffix or not suffix[0].isalpha():
                return True
    return (
        any(caption_text.endswith(marker.lower()) for marker in CONTINUATION_END_MARKERS)
        or any(marker.lower() in caption_text for marker in CONTINUATION_INLINE_MARKERS)
    )


def _is_post_table_non_continuation_caption(table_block, caption_block) -> bool:
    """判断 caption 是否是误挂到表格下方的新段落标题。

    这类 caption 位于 table body 下方，且不含续表标记；它不应作为
    当前表的新标题阻断跨页合并，后续会被恢复成独立 text block。
    """
    if _is_continuation_caption(caption_block):
        return False

    body_block = _find_table_body_block(table_block)
    if body_block is None:
        return False

    body_bbox = body_block.get("bbox")
    caption_bbox = caption_block.get("bbox")
    if not body_bbox or not caption_bbox:
        return False

    return caption_bbox[1] >= body_bbox[3]


def _get_post_table_caption_blocks(table_block):
    """收集当前表格下方、需要恢复为普通文本的非续表 caption。"""
    return [
        block for block in table_block["blocks"]
        if block["type"] == BlockType.TABLE_CAPTION
        and _is_post_table_non_continuation_caption(table_block, block)
    ]


def _restore_post_table_captions_as_text(page_info, table_block, caption_blocks) -> None:
    """将误挂到表格下方的 caption 迁回当前页，作为独立 text block 输出。"""
    if not caption_blocks:
        return

    para_blocks = page_info.get("para_blocks", [])
    try:
        insert_idx = para_blocks.index(table_block) + 1
    except ValueError:
        return

    restored_blocks = []
    for caption_block in caption_blocks:
        text_block = deepcopy(caption_block)
        text_block["type"] = BlockType.TEXT
        restored_blocks.append(text_block)

    para_blocks[insert_idx:insert_idx] = restored_blocks
    restored_caption_ids = {id(block) for block in caption_blocks}
    table_block["blocks"] = [
        block for block in table_block["blocks"]
        if id(block) not in restored_caption_ids
    ]


def _refresh_table_state_metrics(state: TableMergeState) -> None:
    scan = _scan_rows(state.rows)
    state.row_effective_cols = scan.row_effective_cols
    state.total_cols = scan.total_cols
    state.last_data_row_metrics = scan.last_nonempty_row_metrics
    state.tail_occupied = scan.tail_occupied
    state.front_header_info, state.front_first_data_row_metrics = _build_front_cache(state.rows)


def build_table_state_from_html(
    html: str,
    max_header_rows: int = MAX_HEADER_ROWS,
) -> TableMergeState | None:
    """从原始 HTML 构建 TableMergeState，不依赖 MinerU block 结构。

    供外部工具（如 mineru-vl-utils）调用，用于跨页表格结构检测。
    返回的 state 仅可用于 can_merge_by_structure()，不可传入 can_merge_tables()。
    """
    if not html:
        return None

    soup = BeautifulSoup(html, "html.parser")
    tbody = soup.find("tbody") or soup.find("table")
    rows = soup.find_all("tr")
    if not rows:
        return None

    scan = _scan_rows(rows)
    front_header_info, front_first_data_row_metrics = _build_front_cache(rows, max_header_rows=max_header_rows)

    return TableMergeState(
        owner_block={},
        body_span={},
        soup=soup,
        tbody=tbody,
        rows=rows,
        total_cols=scan.total_cols,
        front_header_info=front_header_info,
        front_first_data_row_metrics=front_first_data_row_metrics,
        last_data_row_metrics=scan.last_nonempty_row_metrics,
        row_effective_cols=scan.row_effective_cols,
        tail_occupied=scan.tail_occupied,
    )


def _build_table_state(table_block, max_header_rows: int = MAX_HEADER_ROWS) -> TableMergeState | None:
    body_span = _find_table_body_span(table_block)
    if body_span is None:
        return None

    if body_span.get('text_fallback'):
        return None

    html = body_span.get("html", "")
    if not html:
        return None

    soup = BeautifulSoup(html, "html.parser")
    tbody = soup.find("tbody") or soup.find("table")
    rows = soup.find_all("tr")
    scan = _scan_rows(rows)
    front_header_info, front_first_data_row_metrics = _build_front_cache(rows, max_header_rows=max_header_rows)

    return TableMergeState(
        owner_block=table_block,
        body_span=body_span,
        soup=soup,
        tbody=tbody,
        rows=rows,
        total_cols=scan.total_cols,
        front_header_info=front_header_info,
        front_first_data_row_metrics=front_first_data_row_metrics,
        last_data_row_metrics=scan.last_nonempty_row_metrics,
        row_effective_cols=scan.row_effective_cols,
        tail_occupied=scan.tail_occupied,
    )


def _get_or_create_table_state(
    table_block,
    state_cache: dict[int, TableMergeState],
    max_header_rows: int = MAX_HEADER_ROWS,
) -> TableMergeState | None:
    cache_key = id(table_block)
    state = state_cache.get(cache_key)
    if state is not None:
        return state

    state = _build_table_state(table_block, max_header_rows=max_header_rows)
    if state is not None:
        state_cache[cache_key] = state
    return state


def _serialize_table_state_html(state: TableMergeState) -> None:
    state.body_span["html"] = str(state.soup)
    state.dirty = False


def calculate_table_total_columns(soup):
    """计算表格的总列数，通过分析整个表格结构来处理rowspan和colspan."""
    rows = soup.find_all("tr")
    return _scan_rows(rows).total_cols if rows else 0


def build_table_occupied_matrix(soup):
    """构建表格的占用矩阵，返回每行的有效列数."""
    rows = soup.find_all("tr")
    if not rows:
        return {}

    scan = _scan_rows(rows)
    return {
        row_idx: effective_cols
        for row_idx, effective_cols in enumerate(scan.row_effective_cols)
    }


def calculate_row_effective_columns(soup, row_idx):
    """计算指定行的有效列数（考虑rowspan占用）."""
    row_effective_cols = build_table_occupied_matrix(soup)
    return row_effective_cols.get(row_idx, 0)


def calculate_row_columns(row):
    """计算表格行的实际列数，考虑colspan属性."""
    cells = row.find_all(["td", "th"])
    column_count = 0

    for cell in cells:
        colspan = int(cell.get("colspan", 1))
        column_count += colspan

    return column_count


def calculate_visual_columns(row):
    """计算表格行的视觉列数（实际td/th单元格数量，不考虑colspan）."""
    cells = row.find_all(["td", "th"])
    return len(cells)


def _scan_row_visual_sources(rows, target_row_index: int, initial_occupied=None) -> tuple[dict[int, tuple[int, int]], int]:
    """扫描到目标行，记录每个视觉列当前由哪个源单元格占据。"""
    if target_row_index < 0:
        target_row_index += len(rows)
    if target_row_index < 0 or target_row_index >= len(rows):
        return {}, 0

    # occupied[row_idx][col_idx] = (source_row_idx, source_cell_idx)
    occupied = {row: {col: (-1, -1) for col in cols}
                for row, cols in (initial_occupied or {}).items()}
    total_cols = 0

    for r_idx in range(target_row_index + 1):
        occupied_row = occupied.setdefault(r_idx, {})
        col_idx = 0
        cells = rows[r_idx].find_all(["td", "th"])
        for cell_idx, cell in enumerate(cells):
            while col_idx in occupied_row:
                col_idx += 1
            colspan = int(cell.get("colspan", 1))
            rowspan = int(cell.get("rowspan", 1))
            source_marker = (r_idx, cell_idx)
            for ro in range(rowspan):
                target_idx = r_idx + ro
                occ = occupied.setdefault(target_idx, {})
                for c in range(col_idx, col_idx + colspan):
                    occ[c] = source_marker
            col_idx += colspan
            total_cols = max(total_cols, col_idx)

    return occupied.get(target_row_index, {}), total_cols


def build_visual_col_mapping(rows, target_row_index: int) -> list[int]:
    """构建目标行中每个显式 <td>/<th> 元素到视觉列位置的映射。

    该映射会正确考虑从前序行继承而来的 rowspan 占位。
    """
    if target_row_index < 0:
        target_row_index += len(rows)
    if target_row_index < 0 or target_row_index >= len(rows):
        return []

    target_occupied, _ = _scan_row_visual_sources(rows, target_row_index)

    col_idx = 0
    mapping = []
    target_cells = rows[target_row_index].find_all(["td", "th"])
    for cell in target_cells:
        while col_idx in target_occupied and target_occupied[col_idx][0] < target_row_index:
            col_idx += 1
        mapping.append(col_idx)
        colspan = int(cell.get("colspan", 1))
        col_idx += colspan
    return mapping


def calculate_row_rendered_segments(rows, target_row_index: int) -> int:
    """计算目标行渲染后的视觉段数。

    段数按“渲染出来的单元格块”统计：
    - 当前行显式单元格各算一段，不展开 colspan
    - 从前序行继承而来的 rowspan 占位也算段
    - 只有连续列且来自同一个源单元格时才算同一段
    """
    target_occupied, total_cols = _scan_row_visual_sources(rows, target_row_index)
    if total_cols == 0:
        return 0

    segment_count = 0
    previous_marker: tuple[int, int] | None = None

    for col_idx in range(total_cols):
        marker = target_occupied.get(col_idx)
        if marker is None:
            previous_marker = None
            continue
        if marker != previous_marker:
            segment_count += 1
            previous_marker = marker

    return segment_count


def detect_table_headers(state1: TableMergeState, state2: TableMergeState, max_header_rows: int = MAX_HEADER_ROWS):
    """检测并比较两个表格的表头，仅扫描前几行."""
    front_rows1 = state1.front_header_info[:max_header_rows]
    front_rows2 = state2.front_header_info[:max_header_rows]

    min_rows = min(len(front_rows1), len(front_rows2), max_header_rows)
    header_rows = 0
    headers_match = True
    header_texts = []

    for row_idx in range(min_rows):
        row1 = front_rows1[row_idx]
        row2 = front_rows2[row_idx]
        structure_match = (
            row1.cell_count == row2.cell_count
            and row1.effective_cols == row2.effective_cols
            and row1.colspans == row2.colspans
            and row1.rowspans == row2.rowspans
            and row1.normalized_texts == row2.normalized_texts
        )

        if structure_match:
            header_rows += 1
            header_texts.append(list(row1.display_texts))
        else:
            headers_match = header_rows > 0
            break

    if header_rows == 0:
        header_rows, headers_match, header_texts = _detect_table_headers_visual(
            state1, state2, max_header_rows=max_header_rows
        )

    return header_rows, headers_match, header_texts


def _detect_table_headers_visual(
    state1: TableMergeState,
    state2: TableMergeState,
    max_header_rows: int = MAX_HEADER_ROWS,
):
    """基于视觉一致性检测表头（只比较文本内容，忽略colspan/rowspan差异）."""
    front_rows1 = state1.front_header_info[:max_header_rows]
    front_rows2 = state2.front_header_info[:max_header_rows]

    min_rows = min(len(front_rows1), len(front_rows2), max_header_rows)
    header_rows = 0
    headers_match = True
    header_texts = []

    for row_idx in range(min_rows):
        row1 = front_rows1[row_idx]
        row2 = front_rows2[row_idx]
        if row1.normalized_texts == row2.normalized_texts and row1.effective_cols == row2.effective_cols:
            header_rows += 1
            header_texts.append(list(row1.display_texts))
        else:
            headers_match = header_rows > 0
            break

    if header_rows == 0:
        headers_match = False

    return header_rows, headers_match, header_texts


def _expand_header_count_by_rowspan(rows, header_count: int) -> int:
    """按表头 rowspan 覆盖范围扩展跳过行数。

    跨页续表的第一行表头可能包含 rowspan。如果只跳过已匹配的首行，
    被该 rowspan 覆盖的后续表头行会失去占位来源，合并后形成半截表头。
    因此跳过重复表头时，需要覆盖所有由已跳过表头行跨行占据的行。
    """
    if header_count <= 0 or not rows:
        return header_count

    expanded_header_count = min(header_count, len(rows))
    row_idx = 0
    while row_idx < expanded_header_count:
        row = rows[row_idx]
        for cell in row.find_all(["td", "th"]):
            rowspan = int(cell.get("rowspan", 1))
            if rowspan > 1:
                expanded_header_count = max(expanded_header_count, row_idx + rowspan)
                expanded_header_count = min(expanded_header_count, len(rows))
        row_idx += 1

    return expanded_header_count


def can_merge_by_structure(
    current_state: TableMergeState,
    previous_state: TableMergeState,
    current_bbox: tuple[float, float, float, float] | None = None,
    previous_bbox: tuple[float, float, float, float] | None = None,
) -> bool:
    """仅基于表格结构判断是否可合并（不检查 caption/footnote）。

    供外部工具调用，忽略 caption 和 footnote 检查。
    """
    if current_bbox is not None and previous_bbox is not None:
        x0_t1, _, x1_t1, _ = current_bbox
        x0_t2, _, x1_t2, _ = previous_bbox
        table1_width = x1_t1 - x0_t1
        table2_width = x1_t2 - x0_t2
        if table1_width > 0 and table2_width > 0:
            if abs(table1_width - table2_width) / min(table1_width, table2_width) >= 0.1:
                return False

    if previous_state.total_cols == current_state.total_cols:
        return True

    return check_rows_match(previous_state, current_state)


def can_merge_tables(current_state: TableMergeState, previous_state: TableMergeState):
    """判断两个表格是否可以合并."""
    current_table_block = current_state.owner_block
    previous_table_block = previous_state.owner_block

    if "blocks" not in previous_table_block or "blocks" not in current_table_block:
        raise ValueError(
            "can_merge_tables() requires owner_block with 'blocks' key. "
            "For HTML-only states from build_table_state_from_html(), use can_merge_by_structure() instead."
        )

    footnote_count = sum(
        1 for block in previous_table_block["blocks"] if block["type"] == BlockType.TABLE_FOOTNOTE
    )
    caption_blocks = [
        block for block in current_table_block["blocks"] if block["type"] == BlockType.TABLE_CAPTION
    ]
    merge_caption_blocks = [
        block for block in caption_blocks
        if not _is_post_table_non_continuation_caption(current_table_block, block)
    ]
    if merge_caption_blocks:
        has_continuation_marker = any(
            _is_continuation_caption(block) for block in merge_caption_blocks
        )

        if not has_continuation_marker:
            return False

        if footnote_count > 1:
            return False
    elif footnote_count > 0:
        return False

    x0_t1, _, x1_t1, _ = current_table_block["bbox"]
    x0_t2, _, x1_t2, _ = previous_table_block["bbox"]
    table1_width = x1_t1 - x0_t1
    table2_width = x1_t2 - x0_t2

    if abs(table1_width - table2_width) / min(table1_width, table2_width) >= 0.1:
        return False

    if previous_state.total_cols == current_state.total_cols:
        return True

    return check_rows_match(previous_state, current_state)


def check_rows_match(previous_state: TableMergeState, current_state: TableMergeState):
    """检查表格边界行是否匹配."""
    last_row_metrics = previous_state.last_data_row_metrics
    if last_row_metrics is None:
        return False

    header_count, _, _ = detect_table_headers(previous_state, current_state)
    header_count = _expand_header_count_by_rowspan(current_state.rows, header_count)
    first_data_row_metrics = current_state.front_first_data_row_metrics.get(header_count)
    if first_data_row_metrics is None:
        return False

    previous_rendered_segments = calculate_row_rendered_segments(previous_state.rows, last_row_metrics.row_idx)
    current_rendered_segments = calculate_row_rendered_segments(current_state.rows, first_data_row_metrics.row_idx)

    return (
        last_row_metrics.effective_cols == first_data_row_metrics.effective_cols
        or last_row_metrics.actual_cols == first_data_row_metrics.actual_cols
        or previous_rendered_segments == current_rendered_segments
    )


def check_row_columns_match(row1, row2):
    cells1 = row1.find_all(["td", "th"])
    cells2 = row2.find_all(["td", "th"])
    if len(cells1) != len(cells2):
        return False
    for cell1, cell2 in zip(cells1, cells2):
        colspan1 = int(cell1.get("colspan", 1))
        colspan2 = int(cell2.get("colspan", 1))
        if colspan1 != colspan2:
            return False
    return True


def adjust_table_rows_colspan(
    rows,
    start_idx,
    end_idx,
    row_effective_cols,
    reference_structure,
    reference_visual_cols,
    target_cols,
    match_reference_row,
):
    """调整表格行的colspan属性以匹配目标列数."""
    reference_row_copy = deepcopy(match_reference_row)

    for row_idx in range(start_idx, end_idx):
        row = rows[row_idx]
        cells = row.find_all(["td", "th"])
        if not cells:
            continue

        current_row_effective_cols = row_effective_cols[row_idx]
        current_row_cols = calculate_row_columns(row)

        if current_row_effective_cols >= target_cols or current_row_cols >= target_cols:
            continue

        if calculate_visual_columns(row) == reference_visual_cols:
            if len(cells) == len(reference_structure):
                for cell_idx, cell in enumerate(cells):
                    reference_colspan = reference_structure[cell_idx]
                    if reference_colspan > 1:
                        cell["colspan"] = str(reference_colspan)
                    else:
                        cell.attrs.pop("colspan", None)
        else:
            cols_diff = target_cols - current_row_effective_cols
            if cols_diff > 0:
                last_cell = cells[-1]
                current_last_span = int(last_cell.get("colspan", 1))
                last_cell["colspan"] = str(current_last_span + cols_diff)


def _align_rendered_column_grid(source_state, reference_state, source_row_idx, reference_row_idx):
    """Map matching rendered boundary cells to one logical grid, including rowspans."""
    def boundaries(rows, row_idx):
        occupied, total = _scan_row_visual_sources(rows, row_idx)
        if not total or len(occupied) != total:
            return None
        return [0] + [col for col in range(1, total)
                      if occupied[col] != occupied[col-1]] + [total]

    source = boundaries(source_state.rows, source_row_idx)
    reference = boundaries(reference_state.rows, reference_row_idx)
    if (source is None or reference is None or len(source) != len(reference)
            or source[-1] != source_state.total_cols
            or reference[-1] != reference_state.total_cols):
        return False
    mapping = dict(zip(source, reference))
    occupied = {}
    updates = []
    # Compute every original placement before changing spans: later rows may
    # inherit the very cells whose widths are being expanded.
    for row_idx, row in enumerate(source_state.rows):
        row_occupied = occupied.setdefault(row_idx, set())
        col = 0
        for cell in row.find_all(["td", "th"]):
            while col in row_occupied:
                col += 1
            end = col + int(cell.get("colspan", 1))
            if col not in mapping or end not in mapping:
                return False
            updates.append((cell, mapping[end] - mapping[col]))
            for target in range(row_idx, row_idx + int(cell.get("rowspan", 1))):
                occupied.setdefault(target, set()).update(range(col, end))
            col = end
    for cell, colspan in updates:
        if colspan > 1:
            cell["colspan"] = str(colspan)
        else:
            cell.attrs.pop("colspan", None)
    _refresh_table_state_metrics(source_state)
    return True


def _cell_has_semantic_content(cell) -> bool:
    """判断单元格是否仍包含用户可见的语义内容。"""
    if cell is None:
        return False
    if cell.get_text(strip=True):
        return True

    return (
        cell.find(["img", "svg", "math", "eq", "table", "figure", "object", "embed", "canvas"])
        is not None
    )


_CELL_TEXT_INLINE_TAGS = frozenset({
    "a", "abbr", "b", "bdi", "bdo", "big", "cite", "del", "em", "font",
    "i", "ins", "mark", "s", "small", "span", "strike", "strong", "sub", "sup", "u",
})


def _collect_cell_edge(cell, from_end, parts):
    """只在整段可穿过时返回 True，嵌套对象也会截断外层遍历。"""
    if cell is None or cell.get("data-block-type") in {"equation", "code", "code_body", "algorithm", "algorithm_body"}:
        return False
    children = reversed(cell.contents) if from_end else iter(cell.contents)
    for child in children:
        if type(child) is NavigableString:
            if child:
                parts.append((str(child), child))
        elif isinstance(child, Tag) and child.name in _CELL_TEXT_INLINE_TAGS:
            if not _collect_cell_edge(child, from_end, parts):
                return False
        else:
            return False
    return True


def _cell_boundary_text(cell, *, from_end: bool) -> tuple[str, NavigableString | None]:
    parts = []
    _collect_cell_edge(cell, from_end, parts)
    edge = parts[0][1] if parts else None
    if from_end:
        parts.reverse()
    return "".join(text for text, _ in parts), edge


def _append_merged_cell_content(target, source) -> None:
    previous, last_node = _cell_boundary_text(target, from_end=True)
    current, _ = _cell_boundary_text(source, from_end=False)
    if previous and current and not previous[-1].isspace() and not current[0].isspace():
        if continues_cell(previous, current):
            processed, separator = previous.removesuffix("\u00ad"), ""
        else:
            processed, separator = resolve_text_line_boundary(previous, next_content=current)
        if last_node is not None and processed == previous[:-1] and (previous.endswith("\u00ad") or is_hyphen_at_line_end(previous)):
            last_node.replace_with(NavigableString(str(last_node)[:-1]))
        if separator:
            target.append(NavigableString(separator))
    for child in list(source.children):
        target.append(child.extract())


def _apply_cell_merge(
    previous_state: TableMergeState,
    current_state: TableMergeState,
    header_count: int,
) -> None:
    """按视觉列范围连接续页单元格，保留未标记的独立空格。"""
    flags = current_state.owner_block.get("cell_merge")
    rows1, rows2 = previous_state.rows, current_state.rows
    if not flags or not rows1 or header_count >= len(rows2):
        return

    last = len(rows1) - 1
    previous_columns, _ = _scan_row_visual_sources(rows1, last)
    next_columns, _ = _scan_row_visual_sources(
        rows2[header_count:], 0, previous_state.tail_occupied
    )
    first_row = rows2[header_count]
    transferred = False
    source = first_row.find_all(["td", "th"])

    for start, marker in sorted(next_columns.items()):
        if marker[0] != 0 or next_columns.get(start - 1) == marker:
            continue
        cell = source[marker[1]]
        end = start + int(cell.get("colspan", 1))
        target_marker = previous_columns.get(start)
        if (
            end > len(flags)
            or not all(flag == 1 for flag in flags[start:end])
            or any(next_columns.get(col) != marker for col in range(start, end))
            or target_marker is None
            or previous_columns.get(start - 1) == target_marker
            or previous_columns.get(end) == target_marker
            or any(previous_columns.get(col) != target_marker for col in range(start, end))
        ):
            continue
        target_row, target_index = target_marker
        target = rows1[target_row].find_all(["td", "th"])[target_index]
        if _cell_has_semantic_content(cell):
            _append_merged_cell_content(target, cell)
        # 目标可能起始于上一页更早的一行，跨度按整张表的行号计算。
        target["rowspan"] = str(len(rows1) + int(cell.get("rowspan", 1)) - target_row)
        cell.extract()
        transferred = True

    if not transferred:
        return
    if not first_row.find_all(["td", "th"], recursive=False):
        # 整行均被消费才删除；穿过该行的所有上一页单元格都少跨一行。
        for row, index in set(previous_columns.values()):
            target = rows1[row].find_all(["td", "th"])[index]
            rowspan = int(target.get("rowspan", 1))
            if row + rowspan <= len(rows1):
                continue
            if rowspan > 2:
                target["rowspan"] = str(rowspan - 1)
            else:
                target.attrs.pop("rowspan", None)
        first_row.extract()
        rows2.pop(header_count)
    _refresh_table_state_metrics(previous_state)


def _infer_sparse_continuation_cell_merge(
    previous_state: TableMergeState,
    current_state: TableMergeState,
    header_count: int,
) -> list[int] | None:
    """Infer a page-break continuation row split across matching table cells.

    A continuation is deliberately recognized only when the next-page first
    data row is sparse, has no key in its first visual column, and every piece
    continues an already populated cell in the preceding row.  Requiring a
    following anchored row avoids consuming a legitimate last/only data row.
    """
    if current_state.owner_block.get("cell_merge") or not previous_state.rows:
        return None
    if header_count + 1 >= len(current_state.rows):
        return None
    if previous_state.total_cols != current_state.total_cols:
        return None

    previous_row = previous_state.rows[-1]
    continuation_row = current_state.rows[header_count]
    following_row = current_state.rows[header_count + 1]
    previous_cells = previous_row.find_all(["td", "th"])
    continuation_cells = continuation_row.find_all(["td", "th"])
    following_cells = following_row.find_all(["td", "th"])
    if not previous_cells or not continuation_cells or not following_cells:
        return None

    def visual_cells(rows, row_idx, cells):
        result = {}
        for cell, start in zip(cells, build_visual_col_mapping(rows, row_idx)):
            for col in range(start, start + int(cell.get("colspan", 1))):
                result[col] = cell
        return result

    previous_map = visual_cells(previous_state.rows, len(previous_state.rows) - 1, previous_cells)
    continuation_map = visual_cells(current_state.rows, header_count, continuation_cells)
    following_map = visual_cells(current_state.rows, header_count + 1, following_cells)

    # Both the preceding and following rows must carry a first-column key;
    # the continuation itself must not, which is the page-break signature.
    if not _cell_has_semantic_content(previous_map.get(0)):
        return None
    if _cell_has_semantic_content(continuation_map.get(0)):
        return None
    if not _cell_has_semantic_content(following_map.get(0)):
        return None

    populated = sorted({col for col, cell in continuation_map.items() if _cell_has_semantic_content(cell)})
    max_sparse = max(2, previous_state.total_cols // 3)
    if not populated or len(populated) > max_sparse:
        return None
    if any(not _cell_has_semantic_content(previous_map.get(col)) for col in populated):
        return None

    flags = [0] * previous_state.total_cols
    # 已确认是续行时，列对齐的空白占位也随续行合并。
    for col, cell in continuation_map.items():
        if col < len(flags) and (col in populated or (
            col in previous_map and not _cell_has_semantic_content(cell)
        )):
            flags[col] = 1
    return flags


def perform_table_merge(
    previous_state: TableMergeState,
    current_state: TableMergeState,
    previous_table_block,
    wait_merge_table_footnotes,
):
    """执行表格合并操作."""
    header_count, _, _ = detect_table_headers(previous_state, current_state)
    header_count = _expand_header_count_by_rowspan(current_state.rows, header_count)

    rows1 = previous_state.rows
    rows2 = current_state.rows

    same_grid = previous_state.total_cols == current_state.total_cols
    previous_adjusted = False

    if rows1 and rows2 and header_count < len(rows2):
        last_row1 = rows1[-1]
        first_data_row2 = rows2[header_count]
        table_cols1 = previous_state.total_cols
        table_cols2 = current_state.total_cols

        if table_cols1 > table_cols2 and not _align_rendered_column_grid(
                current_state, previous_state, header_count, len(rows1)-1):
            reference_structure = [
                int(cell.get("colspan", 1)) for cell in last_row1.find_all(["td", "th"])
            ]
            reference_visual_cols = calculate_visual_columns(last_row1)
            adjust_table_rows_colspan(
                rows2,
                header_count,
                len(rows2),
                current_state.row_effective_cols,
                reference_structure,
                reference_visual_cols,
                table_cols1,
                first_data_row2,
            )
        elif table_cols2 > table_cols1 and not _align_rendered_column_grid(
                previous_state, current_state, len(rows1)-1, header_count):
            reference_structure = [
                int(cell.get("colspan", 1)) for cell in first_data_row2.find_all(["td", "th"])
            ]
            reference_visual_cols = calculate_visual_columns(first_data_row2)
            adjust_table_rows_colspan(
                rows1,
                0,
                len(rows1),
                previous_state.row_effective_cols,
                reference_structure,
                reference_visual_cols,
                table_cols2,
                last_row1,
            )
            previous_adjusted = True

    if previous_adjusted:
        _refresh_table_state_metrics(previous_state)

    inferred_cell_merge = _infer_sparse_continuation_cell_merge(
        previous_state, current_state, header_count
    )
    if inferred_cell_merge:
        current_state.owner_block["cell_merge"] = inferred_cell_merge
    _apply_cell_merge(previous_state, current_state, header_count)

    appended_rows = rows2[header_count:]
    append_start_idx = len(previous_state.rows)
    merged_rows = []

    if previous_state.tbody and current_state.tbody:
        for row in appended_rows:
            row.extract()
            previous_state.tbody.append(row)
            merged_rows.append(row)

    previous_state.rows.extend(merged_rows)

    # Header expansion removes all spans originating in repeated headers.
    # Reuse unchanged row metrics only when no cells cross the join.
    if (
        merged_rows and same_grid and not previous_state.tail_occupied
        and not current_state.owner_block.get("cell_merge")
    ):
        previous_state.row_effective_cols.extend(current_state.row_effective_cols[header_count:])
        last = current_state.last_data_row_metrics
        if last is not None and last.row_idx >= header_count:
            previous_state.last_data_row_metrics = replace(
                last, row_idx=append_start_idx + last.row_idx - header_count
            )
        previous_state.tail_occupied = deepcopy(current_state.tail_occupied)
    elif merged_rows:
        appended_scan = _scan_rows(
            merged_rows,
            initial_occupied=previous_state.tail_occupied,
            start_row_idx=append_start_idx,
        )
        previous_state.row_effective_cols.extend(appended_scan.row_effective_cols)
        previous_state.total_cols = max(previous_state.total_cols, appended_scan.total_cols)
        if appended_scan.last_nonempty_row_metrics is not None:
            previous_state.last_data_row_metrics = appended_scan.last_nonempty_row_metrics
        previous_state.tail_occupied = appended_scan.tail_occupied

    previous_table_block["blocks"] = [
        block for block in previous_table_block["blocks"] if block["type"] != BlockType.TABLE_FOOTNOTE
    ]
    for table_footnote in wait_merge_table_footnotes:
        temp_table_footnote = table_footnote.copy()
        temp_table_footnote[SplitFlag.CROSS_PAGE] = True
        previous_table_block["blocks"].append(temp_table_footnote)

    previous_state.dirty = True


def _normalize_bbox(bbox: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _is_seal_block(block: Any) -> bool:
    """判断 para_block 是否为印章图像块。"""
    if not isinstance(block, dict) or block.get("type") != BlockType.IMAGE:
        return False
    if block.get("sub_type") == "seal" or block.get("original_label") == "seal":
        return True
    for child in block.get("blocks", ()):
        if not isinstance(child, dict) or child.get("type") != BlockType.IMAGE_BODY:
            continue
        if child.get("original_label") == "seal":
            return True
        for line in child.get("lines", ()):
            for span in line.get("spans", ()) if isinstance(line, dict) else ():
                if isinstance(span, dict) and span.get("original_label") == "seal":
                    return True
    return False


def _block_geometry(block: dict[str, Any]) -> tuple[float, float, float, float] | None:
    bbox = _normalize_bbox(block.get("bbox"))
    if bbox is not None:
        return bbox
    for child in block.get("blocks", ()):
        if isinstance(child, dict) and child.get("type") in (BlockType.TABLE_BODY, BlockType.IMAGE_BODY):
            bbox = _normalize_bbox(child.get("bbox"))
            if bbox is not None:
                return bbox
    return None


def _seal_overlaps_table(seal_block: dict[str, Any], table_block: dict[str, Any]) -> bool:
    """题注归属和续表判断共用原始浮点框，缺框或仅贴边的印章不算压表。"""
    seal_box = _block_geometry(seal_block)
    table_box = _block_geometry(table_block)
    return (
        seal_box is not None
        and table_box is not None
        and calculate_overlap_area_2_minbox_area_ratio(seal_box, table_box) > 0
    )


def _find_boundary_table_index(para_blocks: list[Any], *, from_end: bool) -> int | None:
    """从页边界找最近的表，沿途的印章必须都与这张表相交。"""
    indices = range(len(para_blocks) - 1, -1, -1) if from_end else range(len(para_blocks))
    seals: list[dict[str, Any]] = []
    for idx in indices:
        block = para_blocks[idx]
        if not isinstance(block, dict):
            return None
        if _is_seal_block(block):
            seals.append(block)
            continue
        if block.get("type") == BlockType.TABLE:
            return idx if all(_seal_overlaps_table(seal, block) for seal in seals) else None
        return None
    return None


def merge_table(page_info_list):
    """合并跨页表格."""
    state_cache: dict[int, TableMergeState] = {}

    for page_idx in range(len(page_info_list) - 1, -1, -1):
        if page_idx == 0:
            continue

        page_info = page_info_list[page_idx]
        previous_page_info = page_info_list[page_idx - 1]

        current_idx = _find_boundary_table_index(page_info.get("para_blocks") or [], from_end=False)
        previous_idx = _find_boundary_table_index(previous_page_info.get("para_blocks") or [], from_end=True)
        if current_idx is None or previous_idx is None:
            continue

        current_table_block = page_info["para_blocks"][current_idx]
        previous_table_block = previous_page_info["para_blocks"][previous_idx]

        current_state = _get_or_create_table_state(current_table_block, state_cache)
        previous_state = _get_or_create_table_state(previous_table_block, state_cache)
        if current_state is None or previous_state is None:
            continue

        post_table_caption_blocks = _get_post_table_caption_blocks(current_table_block)
        wait_merge_table_footnotes = [
            block for block in current_table_block["blocks"] if block["type"] == BlockType.TABLE_FOOTNOTE
        ]

        if not can_merge_tables(current_state, previous_state):
            continue

        perform_table_merge(
            previous_state,
            current_state,
            previous_table_block,
            wait_merge_table_footnotes,
        )
        _restore_post_table_captions_as_text(
            page_info,
            current_table_block,
            post_table_caption_blocks,
        )

        # Reverse traversal never revisits this page. Its rows now belong to
        # previous_state, so retaining all suffixes would cost quadratic space.
        state_cache.pop(id(current_table_block))
        for block in current_table_block["blocks"]:
            block["lines"] = []
            block[SplitFlag.LINES_DELETED] = True

    for state in state_cache.values():
        if state.dirty:
            _serialize_table_state_html(state)
