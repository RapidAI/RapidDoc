"""验证 DOCX 与 DOC 纯原生两级分页（XML 分页信号 + Pages 校准兜底）及内容无损。"""

from __future__ import annotations

from io import BytesIO
from zipfile import ZipFile

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from rapid_doc._vendor.docvortex_core.analyzers.native.office.doc.doc_converter import DocConverter
from rapid_doc._vendor.docvortex_core.analyzers.native.office.doc.models import (
    DocDocument,
    DocParagraph,
    DocSection,
    DocTable,
    DocTableCell,
    DocTableRow,
    DocTextRun,
)
from rapid_doc._vendor.docvortex_core.analyzers.native.office.docx.docx_converter import DocxConverter
from rapid_doc._vendor.docvortex_core.content.spans import inline_span_plain_text
from rapid_doc._vendor.docvortex_core.schema import BlockType


def _save_docx(document: Document, *, app_pages: int | None = None) -> BytesIO:
    buf = BytesIO()
    document.save(buf)
    if app_pages is None:
        buf.seek(0)
        return buf
    buf.seek(0)
    out = BytesIO()
    app_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
        f"<Pages>{app_pages}</Pages>"
        "<Application>WPS Office</Application>"
        "</Properties>"
    ).encode("utf-8")
    with ZipFile(buf, "r") as src, ZipFile(out, "w") as dst:
        has_app = False
        for item in src.infolist():
            if item.filename == "docProps/app.xml":
                dst.writestr(item, app_xml)
                has_app = True
            else:
                dst.writestr(item, src.read(item.filename))
        if not has_app:
            dst.writestr("docProps/app.xml", app_xml)
    out.seek(0)
    return out


def _page_texts(pages: list[list[dict]]) -> list[list[str]]:
    result: list[list[str]] = []
    for page in pages:
        items: list[str] = []
        for block in page:
            content = block.get("content")
            if isinstance(content, list):
                items.append(inline_span_plain_text(content))
            elif isinstance(content, str):
                items.append(block.get("type", ""))
        result.append(items)
    return result


def test_docx_lrpb_br_pbb_and_deduplication() -> None:
    """验证 lastRenderedPageBreak、br(page)、pageBreakBefore 及相邻重叠去重与 val='0' 忽略。"""
    doc = Document()
    doc.add_paragraph("第一页")

    # 显式 br(page) 空段 + 紧邻下段首部的 lastRenderedPageBreak 只能切 1 次页
    p_br = doc.add_paragraph()
    run_br = p_br.add_run()
    br = OxmlElement("w:br")
    br.set(qn("w:type"), "page")
    run_br._r.append(br)

    p2 = doc.add_paragraph()
    r2 = p2.add_run()
    r2._r.append(OxmlElement("w:lastRenderedPageBreak"))
    t2 = OxmlElement("w:t")
    t2.text = "第二页"
    r2._r.append(t2)

    # pageBreakBefore w:val="0" 不应切页（WPS 文档常见关闭标记）
    p2_same = doc.add_paragraph("仍在第二页")
    pbb_off = OxmlElement("w:pageBreakBefore")
    pbb_off.set(qn("w:val"), "0")
    p2_same._p.get_or_add_pPr().append(pbb_off)

    # 显式启用 pageBreakBefore 应切到第三页
    p3 = doc.add_paragraph("第三页")
    p3._p.get_or_add_pPr().append(OxmlElement("w:pageBreakBefore"))

    # 纯软分页缓存切到第四页
    p4 = doc.add_paragraph()
    r4 = p4.add_run()
    r4._r.append(OxmlElement("w:lastRenderedPageBreak"))
    t4 = OxmlElement("w:t")
    t4.text = "第四页"
    r4._r.append(t4)

    conv = DocxConverter()
    conv.convert(_save_docx(doc))
    assert _page_texts(conv.pages) == [
        ["第一页"],
        ["第二页", "仍在第二页"],
        ["第三页"],
        ["第四页"],
    ]


def test_docx_cross_page_table_stays_intact_and_advances_following_pages() -> None:
    """验证跨页表格不被拆分、同行多列 lrpb 去重，且后续正文落在正确页码，分节页眉挂到新节首页。"""
    doc = Document()
    doc.sections[0].header.paragraphs[0].text = "节1页眉"
    doc.add_paragraph("表前正文")

    tbl = doc.add_table(rows=3, cols=2)
    tbl.cell(0, 0).text = "H1"
    tbl.cell(0, 1).text = "H2"
    tbl.cell(1, 0).text = "R1C1"
    tbl.cell(1, 1).text = "R1C2"
    tbl.cell(2, 0).text = "R2C1"
    tbl.cell(2, 1).text = "R2C2"

    # 第 2 行两列各自包含一个 lastRenderedPageBreak，应去重为跨 1 页（而非 2 页）
    for col in (0, 1):
        run = tbl.cell(2, col).paragraphs[0].runs[0]
        run._r.insert(0, OxmlElement("w:lastRenderedPageBreak"))

    doc.add_paragraph("表后第二页正文")

    sec2 = doc.add_section()
    sec2.header.is_linked_to_previous = False
    sec2.header.paragraphs[0].text = "节2页眉"
    doc.add_paragraph("第二节正文")

    conv = DocxConverter()
    conv.convert(_save_docx(doc))

    assert len(conv.pages) == 3
    # 第 0 页：表前正文 + 完整单张表格 + 节1页眉
    p0_types = [b["type"] for b in conv.pages[0]]
    assert p0_types.count(BlockType.TABLE) == 1
    assert any(b["type"] == BlockType.HEADER and inline_span_plain_text(b["content"]) == "节1页眉" for b in conv.pages[0])
    # 第 1 页：表后第二页正文（未被表格吞掉，也未错挂节2页眉）
    assert _page_texts([conv.pages[1]]) == [["表后第二页正文"]]
    # 第 2 页：第二节正文 + 节2页眉
    assert any(b["type"] == BlockType.TEXT and inline_span_plain_text(b["content"]) == "第二节正文" for b in conv.pages[2])
    assert any(b["type"] == BlockType.HEADER and inline_span_plain_text(b["content"]) == "节2页眉" for b in conv.pages[2])


def test_docx_tier2_calibrates_wps_like_doc_using_app_pages() -> None:
    """无 lastRenderedPageBreak 的 WPS 类长文档按 app.Pages 校准分页，内容块总数保持完全一致。"""
    doc = Document()
    for i in range(60):
        doc.add_paragraph(f"第{i + 1}段：" + "这是一段用于测试流式分页估算的中文正文内容。" * 4)

    conv = DocxConverter()
    conv.convert(_save_docx(doc, app_pages=4))

    assert len(conv.pages) == 4
    flat_texts = [inline_span_plain_text(b["content"]) for page in conv.pages for b in page]
    assert len(flat_texts) == 60
    assert flat_texts[0].startswith("第1段：")
    assert flat_texts[-1].startswith("第60段：")
    # 每页都有内容，未全挤在第 0 页
    assert all(len(page) > 0 for page in conv.pages)


def test_doc_hard_breaks_and_meta_pages_calibration() -> None:
    """DOC 支持段内硬分页符、段前分页与 SummaryInformation.num_pages 校准，且表块完整、页眉挂节首页。"""
    paras = [
        DocParagraph(
            cp_start=i * 100,
            cp_end=(i + 1) * 100,
            runs=[DocTextRun(f"段落{i + 1}：" + "测试文本内容" * 20)],
            page_break_before=(i == 10),
        )
        for i in range(20)
    ]
    tbl = DocTable(
        cp_start=2000,
        cp_end=2500,
        rows=[DocTableRow(cells=[DocTableCell(blocks=[DocParagraph(2000, 2050, runs=[DocTextRun("单元格")])])]) for _ in range(5)],
    )
    section = DocSection(
        cp_start=0,
        cp_end=3000,
        elements=[*paras, tbl],
        headers=[DocParagraph(0, 10, runs=[DocTextRun("DOC页眉")])],
    )
    doc = DocDocument(sections=[section])
    pages = DocConverter._document_pages(doc, meta_pages=4)

    assert len(pages) == 4
    # 节页眉仅挂在第 0 页（节首页），不重复污染其他页
    header_pages = [
        idx
        for idx, page in enumerate(pages)
        if any(b["type"] == BlockType.HEADER for b in page)
    ]
    assert header_pages == [0]
    # 表格完整保留 1 个块
    table_blocks = [b for page in pages for b in page if b["type"] == BlockType.TABLE]
    assert len(table_blocks) == 1
    # 段落总数 20 条全部保留
    text_blocks = [b for page in pages for b in page if b["type"] == BlockType.TEXT]
    assert len(text_blocks) == 20
