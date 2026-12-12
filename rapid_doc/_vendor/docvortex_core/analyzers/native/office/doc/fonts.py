"""读取 Word 97–2003 的 SttbfFfn 字体索引表。"""

import struct
from dataclasses import dataclass

from ..legacy.binary import bounded_slice
from .records import DocBudget


SYMBOL_CHARSET = 2


@dataclass(frozen=True, slots=True)
class DocFont:
    """保留 FFN 的字体名及字符集，用于区分普通字体和符号字体。"""

    name: str
    charset: int = 0


def parse_font_table(table_stream: bytes, *, offset: int, size: int, budget: DocBudget) -> tuple[DocFont, ...]:
    """按原始索引读取完整 FFN 的主字体名及字符集，遇到损坏条目即停止。"""
    payload = bounded_slice(table_stream, offset, size)
    if payload is None or len(payload) < 4:
        return ()
    count, extra = struct.unpack_from("<HH", payload)
    if extra != 0:
        return ()
    fonts = []
    cursor = 4
    for _ in range(count):
        budget.charge()
        if cursor >= len(payload):
            break
        entry_size = payload[cursor] + 1
        if entry_size < 42 or cursor + entry_size > len(payload):
            break
        name = payload[cursor + 40 : cursor + entry_size].decode("utf-16le", errors="replace")
        fonts.append(DocFont(name.partition("\0")[0], payload[cursor + 4]))
        cursor += entry_size
    return tuple(fonts)
