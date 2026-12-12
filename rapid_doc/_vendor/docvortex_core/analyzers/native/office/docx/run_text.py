"""保留 python-docx 的 run 文本语义，并按文档顺序补入 w:sym。"""

from docx.oxml.ns import qn
from docx.oxml.xmlchemy import BaseOxmlElement
from docx.text.hyperlink import Hyperlink
from docx.text.run import Run

from .....foundation._symbol_fonts import decode_office_symbol

_SYMBOL = qn("w:sym")
_TEXT_TAGS = {qn(tag) for tag in ("w:br", "w:cr", "w:noBreakHyphen", "w:ptab", "w:t", "w:tab")}


def _decode_docx_sym(node: BaseOxmlElement) -> str:
    """从 w:sym 的字体名与十六进制字符码恢复单个符号。"""
    try:
        code = int(node.get(qn("w:char"), "").strip(), 16)
    except ValueError:
        return ""
    return decode_office_symbol(node.get(qn("w:font"), ""), code) or ""


def _extract_run_text(run: Run) -> str:
    """沿用 CT_R.text 对文本、换行和制表符的转换，额外识别符号节点。"""
    return "".join(
        _decode_docx_sym(child) if child.tag == _SYMBOL else str(child)
        for child in run._element
        if child.tag == _SYMBOL or child.tag in _TEXT_TAGS
    )


def _extract_inline_text(content: Run | Hyperlink) -> str:
    """展开超链接中的各个 run，保留符号及其前后的文本顺序。"""
    if isinstance(content, Hyperlink):
        return "".join(_extract_run_text(run) for run in content.runs)
    return _extract_run_text(content)
