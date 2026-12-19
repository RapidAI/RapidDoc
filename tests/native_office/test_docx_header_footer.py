# Adapted from DocVortex db35cd7, tests/unittest/test_docx_header_footer.py.
"""验证 DOCX 页眉页脚的跨节继承和内容复用。"""

from io import BytesIO

from docx import Document
from docx.document import Document as DocxDocument
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement
from docx.text.paragraph import Paragraph
import pytest

from rapid_doc._vendor.docvortex_core.analyzers.native.office.docx.docx_converter import DocxConverter
from rapid_doc._vendor.docvortex_core.content.spans import inline_span_plain_text, text_spans
from rapid_doc._vendor.docvortex_core.schema import BlockType


def _convert(document: DocxDocument, converter: DocxConverter) -> list[list[dict]]:
    """将测试文档保存为 DOCX 后走完整转换流程。"""
    stream = BytesIO()
    document.save(stream)
    stream.seek(0)
    converter.convert(stream)
    return converter.pages


def test_layout_only_break_does_not_shift_headers() -> None:
    document = Document()
    first = document.sections[0]
    first.start_type = WD_SECTION.CONTINUOUS
    first.top_margin = first.bottom_margin = first.left_margin = first.right_margin = 0
    first.header_distance = first.footer_distance = 0
    first.header.paragraphs[0].text = "Title"
    second = document.add_section()
    second.top_margin = 12700
    last = document.add_section()
    last.header.is_linked_to_previous = False
    last.header.paragraphs[0].text = "Next"
    pages = _convert(document, DocxConverter())
    assert [[inline_span_plain_text(b["content"]) for b in page] for page in pages] == [["Title"], ["Next"]]


@pytest.mark.parametrize("shared", [False, True])
def test_long_header_footer_chain_only_reads_defined_paragraphs(monkeypatch, shared: bool) -> None:
    """上千节无定义或继承首节时，仅读取已有定义一次，保留正文和各页独立的内容。"""
    document = Document()
    document.add_paragraph("开头")
    if shared:
        document.sections[0].header.paragraphs[0].text = "页眉"
        document.sections[0].footer.paragraphs[0].text = "页脚"
    for _ in range(1200):
        document.add_section()
    document.add_paragraph("结尾")

    converter = DocxConverter()
    process = converter._process_header_footer_paragraph
    processed = []

    def process_once(paragraph: Paragraph) -> list[dict]:
        """重复读取时立即失败，避免回归后测试耗时随分节数平方增长。"""
        assert paragraph.text not in processed
        processed.append(paragraph.text)
        return process(paragraph)

    monkeypatch.setattr(converter, "_process_header_footer_paragraph", process_once)
    pages = _convert(document, converter)

    assert len(pages) == 1201
    assert processed == (["页眉", "页脚"] if shared else [])
    expected = (
        [
            {"type": BlockType.HEADER, "content": text_spans("页眉")},
            {"type": BlockType.FOOTER, "content": text_spans("页脚")},
        ]
        if shared
        else []
    )
    assert pages[0] == [{"type": BlockType.TEXT, "content": text_spans("开头")}, *expected]
    assert all(page == expected for page in pages[1:-1])
    assert pages[-1] == [{"type": BlockType.TEXT, "content": text_spans("结尾")}, *expected]
    if shared:
        pages[1][0]["content"][0]["content"] = "仅本页"
        assert pages[2] == expected


def test_header_footer_variants_inherit_and_reset_independently() -> None:
    """各类型独立继承，显式空定义阻断旧内容，隐藏的首页定义可供后续节使用。"""
    document = Document()
    document.settings.odd_and_even_pages_header_footer = True
    first = document.sections[0]
    first.header.paragraphs[0].text = "默认"
    first.even_page_header.paragraphs[0].text = "偶数"
    first.first_page_header.paragraphs[0].text = "首页"
    first.footer.paragraphs[0].text = "页脚"
    first.even_page_footer.paragraphs[0].text = "123"
    first.first_page_footer.paragraphs[0].text = "页脚"

    document.add_section().different_first_page_header_footer = True
    third = document.add_section()
    third.different_first_page_header_footer = False
    third.header.is_linked_to_previous = False
    third.footer.is_linked_to_previous = False
    third.footer.paragraphs[0].text = "新页脚"
    third.first_page_header.is_linked_to_previous = False
    third.first_page_header.paragraphs[0].text = "新首页"
    document.add_section().different_first_page_header_footer = True

    pages = _convert(document, DocxConverter())
    assert [[inline_span_plain_text(block["content"]) for block in page] for page in pages] == [
        ["默认", "偶数", "页脚"],
        ["默认", "偶数", "首页", "页脚"],
        ["偶数", "新页脚"],
        ["偶数", "新首页", "新页脚", "页脚"],
    ]


def test_inherit_header_footer_from_section_inside_content_control() -> None:
    """内容控件中的连续分节提供继承来源，但不占用额外的输出页。"""
    document = Document()
    first = document.sections[0]
    first.start_type = WD_SECTION.CONTINUOUS
    first.top_margin = first.bottom_margin = first.left_margin = first.right_margin = 0
    first.header_distance = first.footer_distance = 0
    first.header.paragraphs[0].text = "页眉"
    first.footer.paragraphs[0].text = "页脚"
    document.add_section()
    document.add_paragraph("正文")

    paragraph = document.paragraphs[0]._p
    control = OxmlElement("w:sdt")
    content = OxmlElement("w:sdtContent")
    paragraph.addprevious(control)
    control.append(content)
    content.append(paragraph)

    assert len(document.sections) == 1
    assert _convert(document, DocxConverter()) == [
        [
            {"type": BlockType.TEXT, "content": text_spans("正文")},
            {"type": BlockType.HEADER, "content": text_spans("页眉")},
            {"type": BlockType.FOOTER, "content": text_spans("页脚")},
        ]
    ]
