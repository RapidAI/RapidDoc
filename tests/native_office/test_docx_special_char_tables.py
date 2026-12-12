# Adapted from DocVortex 0.8.7 (MIT).
# Copyright (c) Opendatalab. All rights reserved.
from io import BytesIO

from docx import Document
from docx.oxml.ns import qn
from lxml import etree
import pytest

from rapid_doc._vendor.docvortex_core.analyzers.native.office.docx.docx_converter import DocxConverter

NO_BREAK_HYPHEN = "‑"


SOFT_HYPHEN = "­"


def _save_docx_bytes(doc: Document) -> bytes:
    """将内存中的 DOCX 文档序列化为字节。"""
    buffer = BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def _convert_docx_bytes(file_bytes: bytes) -> list[dict]:
    """调用当前 Flash DOCX Converter 并拉平分页块。"""
    converter = DocxConverter()
    converter.convert(BytesIO(file_bytes))
    return [block for page in converter.pages for block in page]


def _table_blocks(blocks: list[dict]) -> list[dict]:
    """从拉平块列表中筛选表格块。"""
    return [block for block in blocks if block["type"] == "table"]


def _build_docx_with_no_break_hyphen_table() -> bytes:
    """构造同时含不间断连字符和编号列表的整表丢失用例。"""
    doc = Document()
    doc.add_heading("1 项目概述", level=1)

    table = doc.add_table(rows=2, cols=2)
    paragraph = table.cell(0, 0).paragraphs[0]
    run = paragraph.add_run("NCI")
    etree.SubElement(run._r, qn("w:noBreakHyphen"))
    paragraph.add_run("CTCAE 标准")
    numbered = table.cell(0, 1).paragraphs[0]
    numbered.style = doc.styles["List Number"]
    numbered.add_run("第一条编号内容")

    doc.add_heading("2 进度安排", level=1)
    plain = doc.add_table(rows=1, cols=2)
    plain.cell(0, 0).paragraphs[0].add_run("里程碑")
    plain.cell(0, 1).paragraphs[0].add_run("2026-08-01")
    return _save_docx_bytes(doc)


def _build_docx_with_sym_table(*, char: str) -> bytes:
    """构造同时含 Symbol 字符和编号列表的表格。"""
    doc = Document()
    doc.add_heading("符号表格", level=1)
    table = doc.add_table(rows=1, cols=2)
    paragraph = table.cell(0, 0).paragraphs[0]
    run = paragraph.add_run("符号")
    etree.SubElement(
        run._r,
        qn("w:sym"),
        {qn("w:char"): char, qn("w:font"): "Symbol"},
    )
    paragraph.add_run("结束")
    numbered = table.cell(0, 1).paragraphs[0]
    numbered.style = doc.styles["List Number"]
    numbered.add_run("编号项")
    return _save_docx_bytes(doc)


def _build_plain_docx_table() -> bytes:
    """构造不含特殊字符的普通表格对照组。"""
    doc = Document()
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).paragraphs[0].add_run("APTT")
    table.cell(0, 1).paragraphs[0].add_run("部分凝血酶时间")
    return _save_docx_bytes(doc)


def _build_nested_merged_docx_table() -> bytes:
    """构造含嵌套行、纵向合并和编号样式的完整上下文表格。"""
    doc = Document()
    table = doc.add_table(rows=2, cols=2)
    merged = table.cell(0, 0).merge(table.cell(1, 0))
    merged.paragraphs[0].add_run("纵向合并")
    nested = table.cell(0, 1).add_table(rows=2, cols=1)
    nested.cell(0, 0).paragraphs[0].add_run("嵌套首行")
    numbered = nested.cell(1, 0).paragraphs[0]
    numbered.style = doc.styles["List Number"]
    numbered.add_run("嵌套编号行")
    table.cell(1, 1).paragraphs[0].add_run("外层尾行")
    return _save_docx_bytes(doc)


def _build_docx_with_residual_vmerge_text(*, explicit_continue: bool) -> bytes:
    """构造 continuation 单元格含残留文本且相邻单元格含编号列表的表格。"""
    doc = Document()
    table = doc.add_table(rows=2, cols=2)
    merged = table.cell(0, 0).merge(table.cell(1, 0))
    merged.paragraphs[0].add_run("职责")
    continuation = table._tbl.tr_lst[1].tc_lst[0]
    vmerge = continuation.tcPr.vMerge
    if explicit_continue:
        vmerge.set(qn("w:val"), "continue")
    else:
        vmerge.attrib.pop(qn("w:val"), None)
    residual_run = etree.SubElement(continuation.p_lst[0], qn("w:r"))
    etree.SubElement(residual_run, qn("w:t")).text = "残留"
    numbered = table.cell(0, 1).paragraphs[0]
    numbered.style = doc.styles["List Number"]
    numbered.add_run("编号内容")
    table.cell(1, 1).paragraphs[0].add_run("尾部内容")
    return _save_docx_bytes(doc)


def test_no_break_hyphen_table_not_lost() -> None:
    """验证不间断连字符与编号列表并存时整表不会丢失。"""
    tables = _table_blocks(_convert_docx_bytes(_build_docx_with_no_break_hyphen_table()))

    assert len(tables) == 2
    assert f"NCI{NO_BREAK_HYPHEN}CTCAE" in tables[0]["content"]
    assert "<li>" in tables[0]["content"]
    assert "第一条编号内容" in tables[0]["content"]
    assert "里程碑" in tables[1]["content"]


def test_mapped_sym_table_takes_mammoth_path() -> None:
    """验证普通 Symbol 映射字符与 Mammoth 表格签名保持一致。"""
    tables = _table_blocks(_convert_docx_bytes(_build_docx_with_sym_table(char="0022")))

    assert len(tables) == 1
    assert "∀" in tables[0]["content"]
    assert "<li>" in tables[0]["content"]


def test_f0_sym_table_takes_low_byte_fallback() -> None:
    """验证 F0 前缀 Symbol 字符按 Mammoth 规则使用低字节回退映射。"""
    tables = _table_blocks(_convert_docx_bytes(_build_docx_with_sym_table(char="F0B7")))

    assert len(tables) == 1
    assert "•" in tables[0]["content"]
    assert "<li>" in tables[0]["content"]


def test_plain_table_still_emitted() -> None:
    """验证特殊字符签名修复不影响普通表格。"""
    tables = _table_blocks(_convert_docx_bytes(_build_plain_docx_table()))

    assert len(tables) == 1
    assert "APTT" in tables[0]["content"]


def test_nested_merged_table_uses_recursive_row_signature_and_full_context() -> None:
    """验证 XML/HTML 递归行数对齐后不会进入缺少编号上下文的孤立回退。"""
    file_bytes = _build_nested_merged_docx_table()
    converter = DocxConverter()
    preparsed = converter._preparse_tables_with_mammoth(file_bytes)

    assert len(preparsed) == 1
    assert preparsed[0] is not None
    tables = _table_blocks(_convert_docx_bytes(file_bytes))
    assert len(tables) == 1
    assert "纵向合并" in tables[0]["content"]
    assert "嵌套首行" in tables[0]["content"]
    assert "嵌套编号行" in tables[0]["content"]
    assert "外层尾行" in tables[0]["content"]


@pytest.mark.parametrize("explicit_continue", (True, False))
def test_vmerge_continuation_text_is_ignored_by_table_signature(explicit_continue: bool) -> None:
    """验证两种 OOXML continuation 写法都与 Mammoth 表格文本签名一致。"""
    file_bytes = _build_docx_with_residual_vmerge_text(explicit_continue=explicit_continue)
    converter = DocxConverter()
    preparsed = converter._preparse_tables_with_mammoth(file_bytes)

    assert len(preparsed) == 1
    assert preparsed[0] is not None
    assert "编号内容" in preparsed[0]
    assert "残留" not in preparsed[0]
    tables = _table_blocks(_convert_docx_bytes(file_bytes))
    assert len(tables) == 1
    assert "rowspan=\"2\"" in tables[0]["content"]
    assert "编号内容" in tables[0]["content"]


def test_xml_table_signature_renders_special_chars() -> None:
    """验证 XML 签名保留不间断连字符和软连字符。"""
    doc = Document()
    table = doc.add_table(rows=1, cols=2)
    paragraph = table.cell(0, 0).paragraphs[0]
    run = paragraph.add_run("NCI")
    etree.SubElement(run._r, qn("w:noBreakHyphen"))
    paragraph.add_run("CTCAE")
    second_paragraph = table.cell(0, 1).paragraphs[0]
    second_run = second_paragraph.add_run("软连")
    etree.SubElement(second_run._r, qn("w:softHyphen"))
    second_paragraph.add_run("字符")

    signature = DocxConverter._xml_table_signature(table._tbl)

    assert f"NCI{NO_BREAK_HYPHEN}CTCAE" in signature["text"]
    assert f"软连{SOFT_HYPHEN}字符" in signature["text"]


def test_xml_table_signature_renders_sym_like_mammoth() -> None:
    """验证已映射 Symbol 输出字符，真正未映射 Symbol 输出空字符串。"""
    doc = Document()
    table = doc.add_table(rows=1, cols=2)
    paragraph = table.cell(0, 0).paragraphs[0]
    run = paragraph.add_run("映射")
    etree.SubElement(
        run._r,
        qn("w:sym"),
        {qn("w:char"): "0022", qn("w:font"): "Symbol"},
    )
    paragraph.add_run("结束")
    second_paragraph = table.cell(0, 1).paragraphs[0]
    second_run = second_paragraph.add_run("未映射")
    etree.SubElement(
        second_run._r,
        qn("w:sym"),
        {qn("w:char"): "F0B7", qn("w:font"): "UnknownFont"},
    )
    second_paragraph.add_run("结束")

    signature = DocxConverter._xml_table_signature(table._tbl)

    assert signature["text"] == "映射∀结束未映射结束"


def test_xml_table_signature_excludes_omml_equation_text() -> None:
    """验证 Mammoth 不渲染的 OMML 公式文本不参与表格签名。"""
    doc = Document()
    table = doc.add_table(rows=1, cols=2)
    paragraph = table.cell(0, 0).paragraphs[0]
    run = paragraph.add_run("正文")
    equation = etree.SubElement(run._r, qn("m:oMath"))
    equation_run = etree.SubElement(equation, qn("m:r"))
    etree.SubElement(equation_run, qn("m:t")).text = "E=mc2"
    table.cell(0, 1).paragraphs[0].add_run("单元格")

    signature = DocxConverter._xml_table_signature(table._tbl)

    assert "正文" in signature["text"]
    assert "E=mc2" not in signature["text"]


def _add_symbol(run, font: str = "Symbol", code: str = "F057") -> None:
    """向指定 run 追加带显式字体的符号。"""
    etree.SubElement(run._r, qn("w:sym"), {qn("w:char"): code, qn("w:font"): font})


def test_symbols_in_body_hyperlink_header_and_equations() -> None:
    """通过真实转换检查正文、链接、页眉、公式混排和表格的字符顺序。"""
    from _span_test_utils import inline_text, inline_urls
    from docx.opc.constants import RELATIONSHIP_TYPE

    doc = Document()
    body = doc.add_paragraph()
    run = body.add_run("200M")
    _add_symbol(run, code=" f057 ")
    run.add_text("!")
    link = etree.SubElement(body._p, qn("w:hyperlink"))
    url = "https://example.test/symbol"
    link.set(qn("r:id"), body.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
    link_run = body.add_run("link")
    _add_symbol(link_run, "MT Extra", "F068")
    link.append(link_run._r)
    _add_symbol(doc.sections[0].header.paragraphs[0].add_run("header"), "SymbolMT", "0057")
    table = doc.add_table(rows=1, cols=2)
    _add_symbol(table.cell(0, 0).paragraphs[0].add_run("plain"))
    for paragraph in (doc.add_paragraph(), table.cell(0, 1).paragraphs[0]):
        mixed = paragraph.add_run("left")
        _add_symbol(mixed)
        math = etree.SubElement(mixed._r, qn("m:oMath"))
        etree.SubElement(etree.SubElement(math, qn("m:r")), qn("m:t")).text = "x"
        _add_symbol(mixed, code="F077")

    blocks = _convert_docx_bytes(_save_docx_bytes(doc))
    text, mixed = [b["content"] for b in blocks if b["type"] == "text"]
    assert inline_text(text) == "200MΩ!linkℏ"
    assert inline_urls(text) == [url]
    assert inline_text(mixed) == "leftΩxω"
    assert [inline_text(b["content"]) for b in blocks if b["type"] == "header"] == ["headerΩ"]
    html = _table_blocks(blocks)[0]["content"]
    assert "plainΩ" in html and "leftΩ<eq>x</eq>ω" in html


def test_symbol_run_preserves_python_docx_text_semantics() -> None:
    """同一个 run 中旧元素的可见字符与 python-docx 一致，无效符号不输出。"""
    from rapid_doc._vendor.docvortex_core.analyzers.native.office.docx.run_text import _extract_run_text

    run = Document().add_paragraph().add_run("X")
    for tag in ("tab", "cr", "ptab", "noBreakHyphen", "br", "softHyphen"):
        etree.SubElement(run._r, qn("w:" + tag))
    etree.SubElement(run._r, qn("w:br"), {qn("w:type"): "page"})
    original = run.text
    _add_symbol(run, "OpenSymbol")
    _add_symbol(run, code="invalid")
    _add_symbol(run, code="")
    _add_symbol(run)
    run.add_text("Y")
    assert _extract_run_text(run) == original + "ΩY"


def test_table_preserves_mammoth_copyright_symbol() -> None:
    """匹配的普通表格应保留 Mammoth 能识别的版权符号及其前后文本。"""
    doc = Document()
    run = doc.add_table(rows=1, cols=1).cell(0, 0).paragraphs[0].add_run("X")
    _add_symbol(run, code="F0D3")
    run.add_text("Y")
    [table] = _table_blocks(_convert_docx_bytes(_save_docx_bytes(doc)))
    assert "X©Y" in table["content"]


def test_symbol_tables_keep_document_footnote_numbers() -> None:
    """两张表均保留 Symbol 字符，各自脚注的编号和链接与全篇一致。"""
    from bs4 import BeautifulSoup
    from docx.opc.constants import CONTENT_TYPE, RELATIONSHIP_TYPE
    from docx.opc.packuri import PackURI
    from docx.opc.part import XmlPart

    doc = Document()
    notes = etree.Element(qn("w:footnotes"))
    for i in ("1", "2"):
        doc.add_paragraph("表 " + i)
        paragraph = doc.add_table(rows=1, cols=1).cell(0, 0).paragraphs[0]
        run = paragraph.add_run("数值 " + i)
        _add_symbol(run, "Symbol")
        etree.SubElement(paragraph.add_run()._r, qn("w:footnoteReference"), {qn("w:id"): i})
        note = etree.SubElement(notes, qn("w:footnote"), {qn("w:id"): i})
        note_run = etree.SubElement(etree.SubElement(note, qn("w:p")), qn("w:r"))
        etree.SubElement(note_run, qn("w:t")).text = "注 " + i
    part = XmlPart(PackURI("/word/footnotes.xml"), CONTENT_TYPE.WML_FOOTNOTES, notes, doc.part.package)
    doc.part.relate_to(part, RELATIONSHIP_TYPE.FOOTNOTES)

    tables = _table_blocks(_convert_docx_bytes(_save_docx_bytes(doc)))
    assert len(tables) == 2
    for i, table in enumerate(tables, 1):
        cell = BeautifulSoup(table["content"], "html.parser")
        assert f"数值 {i}Ω" in cell.get_text()
        link = cell.find("a", href=f"#footnote-{i}")
        assert link is not None and link.get_text() == f"[{i}]"


@pytest.mark.parametrize("revision", ["w:del", "w:moveFrom"])
def test_hidden_revision_symbol_preserves_visible_equation(revision: str) -> None:
    """删除或移出修订中的符号不应影响同段可见 OMML 公式的识别。"""
    from _span_test_utils import equation, inline

    doc = Document()
    paragraph = doc.add_paragraph("answer = ")
    math = etree.SubElement(paragraph._p, qn("m:oMath"))
    etree.SubElement(etree.SubElement(math, qn("m:r")), qn("m:t")).text = "x"
    hidden = etree.SubElement(paragraph._p, qn(revision))
    run = paragraph.add_run()
    _add_symbol(run)
    hidden.append(run._r)

    [block] = _convert_docx_bytes(_save_docx_bytes(doc))
    assert block["content"] == [*inline("answer = "), equation("x")]


def test_symbol_only_section_end_stays_on_its_page() -> None:
    """仅含符号和分节符的段落应在分节之前输出。"""
    from _span_test_utils import inline_text

    doc = Document()
    doc.add_section()
    _add_symbol(doc.paragraphs[-1].add_run())
    doc.add_paragraph("next")
    converter = DocxConverter()
    converter.convert(BytesIO(_save_docx_bytes(doc)))
    assert [[inline_text(b["content"]) for b in page if b["type"] == "text"] for page in converter.pages] == [["Ω"], ["next"]]


def test_symbol_only_list_item_ends_its_section() -> None:
    """编号项只有符号时，分节后正文应从下一页开始。"""
    from _span_test_utils import inline_text

    doc = Document()
    doc.add_section()
    item = doc.paragraphs[-1]
    item.style = "List Number"
    _add_symbol(item.add_run())
    doc.add_paragraph("next")
    converter = DocxConverter()
    converter.convert(BytesIO(_save_docx_bytes(doc)))
    [first], [second] = converter.pages
    assert first["type"] == "list" and first["attribute"] == "ordered"
    assert [inline_text(entry["content"]) for entry in first["content"]] == ["Ω"]
    assert second["type"] == "text" and inline_text(second["content"]) == "next"
