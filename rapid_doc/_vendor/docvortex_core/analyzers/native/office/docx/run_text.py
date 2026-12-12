"""保留 python-docx 的 run 文本语义，并按文档顺序补入 w:sym。"""

from functools import lru_cache

from docx.oxml.ns import qn
from docx.oxml.xmlchemy import BaseOxmlElement
from docx.text.hyperlink import Hyperlink
from docx.text.run import Run

from .....foundation._symbol_fonts import (
    decode_canonical_symbol_byte,
    decode_office_symbol,
    is_canonical_symbol_font,
)

_SYMBOL = qn("w:sym")
_TEXT = qn("w:t")
_ASCII = qn("w:ascii")
_HANSI = qn("w:hAnsi")
_SYMBOL_ASCII = {i: v for i in range(32, 128) if (v := decode_canonical_symbol_byte(i))}
_SYMBOL_PUA = {0xF000 + i: v for i in range(32, 256) if (v := decode_canonical_symbol_byte(i))}
_SYMBOL_BOTH = _SYMBOL_ASCII | _SYMBOL_PUA
_TEXT_TAGS = {qn(tag) for tag in ("w:br", "w:cr", "w:noBreakHyphen", "w:ptab", "w:t", "w:tab")}


def _decode_docx_sym(node: BaseOxmlElement) -> str:
    """从 w:sym 的字体名与十六进制字符码恢复单个符号。"""
    try:
        code = int(node.get(qn("w:char"), "").strip(), 16)
    except ValueError:
        return ""
    return decode_office_symbol(node.get(qn("w:font"), ""), code) or ""


@lru_cache(maxsize=128)
def _symbol_mapping(ascii_font: str, high_font: str) -> dict[int, int] | None:
    ascii_symbol = is_canonical_symbol_font(ascii_font)
    high_symbol = is_canonical_symbol_font(high_font)
    if ascii_symbol:
        return _SYMBOL_BOTH if high_symbol else _SYMBOL_ASCII
    return _SYMBOL_PUA if high_symbol else None


def _extract_run_text(run: Run) -> str:
    """沿用 CT_R.text 对文本、换行和制表符的转换，额外识别符号节点。"""
    props = run._element.rPr
    fonts = props.rFonts if props is not None else None
    mapping = _symbol_mapping(fonts.get(_ASCII, ""), fonts.get(_HANSI, "")) if fonts is not None else None
    parts = []
    for child in run._element:
        if child.tag == _SYMBOL:
            parts.append(_decode_docx_sym(child))
        elif child.tag in _TEXT_TAGS:
            value = str(child)
            parts.append(value.translate(mapping) if mapping and child.tag == _TEXT else value)
    return "".join(parts)


def _extract_inline_text(content: Run | Hyperlink) -> str:
    """展开超链接中的各个 run，保留符号及其前后的文本顺序。"""
    if isinstance(content, Hyperlink):
        return "".join(_extract_run_text(run) for run in content.runs)
    return _extract_run_text(content)
