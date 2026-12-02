"""按候选单元格的原始字形基线辨认被合并的独立正文记录。"""

import re
from collections import defaultdict
from decimal import Decimal

from .contracts import NativeTableCandidate, NativeTableText
from .text import build_cell_text

_PLAIN_NUMBER = re.compile(r"[+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def _consecutive_ids(keys, terminal):
    """首列至少四个连续编号，且末列在每个编号的基线上都有 ASCII 数字。"""
    if len(keys) < 4:
        return False
    ids = []
    for row, key in sorted(keys.items()):
        value = terminal.get(row, "")
        if not (key.isascii() and key.isdigit() and value.isascii() and value.isdigit()):
            return False
        # Decimal 从纯数字串精确读取，长编号也不会触发 Python 的字符串转整数位数上限。
        ids.append(int(Decimal(key)))
    return all(b == a + 1 for a, b in zip(ids, ids[1:]))


def _synchronous_measures(labels, cols, label_col):
    """用位集合寻找共享两列不同测量值的不同标签，避免逐对枚举基线。"""
    positions = {row: i for i, (row, _) in enumerate(labels)}
    same_label = defaultdict(int)
    for row, label in labels:
        same_label[label] |= 1 << positions[row]
    measures = []
    for col, values in cols.items():
        if col <= label_col:
            continue
        numbers = {row: value for row, value in values.items() if _PLAIN_NUMBER.fullmatch(value)}
        if len(numbers) < 2:
            continue
        if len(numbers) == 2:
            first, second = sorted(numbers)
            if _PLAIN_NUMBER.fullmatch(numbers[first] + numbers[second]):
                continue
        # 同列的存在掩码减去同值掩码，余下的都是该基线可配对的不同测量值。
        same_value = defaultdict(int)
        present = 0
        for row, value in numbers.items():
            if row not in positions:
                continue
            bit = 1 << positions[row]
            same_value[value] |= bit
            present |= bit
        measures.append((numbers, present, same_value))
    for row, label in labels:
        once = 0
        for numbers, present, same_value in measures:
            if row in numbers:
                peers = present ^ same_value[numbers[row]]
                if once & peers & ~same_label[label]:
                    return True
                once |= peers
    return False


def _collapsed_body_rows_reason(candidate: NativeTableCandidate, text: NativeTableText) -> str | None:
    """只在同一逻辑正文行的非跨格单元中核对连续编号或独立标签与同步测量值。"""
    if len(text.rows) <= candidate.rows or candidate.source not in {"vector_grid", "sparse_multiline"}:
        return None
    glyphs = {glyph.source_index: glyph for glyph in text.glyphs}
    body = defaultdict(dict)
    for cell in candidate.cells:
        if cell.row <= 0 or cell.rowspan != 1 or cell.colspan != 1:
            continue
        baselines = defaultdict(list)
        for index in cell.source_char_indices:
            glyph = glyphs[index]
            baselines[glyph.visual_row].append(glyph)
        if len(baselines) > 1:
            body[cell.row][cell.col] = {
                row: build_cell_text(group, text.median_glyph_height).strip() for row, group in baselines.items()
            }
    for cols in body.values():
        last = candidate.cols - 1
        if candidate.rows == 2 and last >= 2 and 0 in cols and last in cols and _consecutive_ids(cols[0], cols[last]):
            return "consecutive_ids_and_terminal_values"
        for col, values in cols.items():
            labels = [(row, value) for row, value in sorted(values.items()) if value and value[0].isalpha()]
            if len(labels) >= 2 and _synchronous_measures(labels, cols, col):
                return "distinct_labels_and_synchronous_measures"
    return None
