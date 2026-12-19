from dataclasses import replace
from io import BytesIO

import pytest
from reportlab.pdfgen.canvas import Canvas

from rapid_doc._vendor.docvortex_core.analyzers.native.pdf._table_recovery.contracts import NativeTableGlyph, NativeTableInput
from rapid_doc._vendor.docvortex_core.analyzers.native.pdf._table_recovery.text import build_cell_text, build_cell_text_parts, cell_text_rows
from rapid_doc._vendor.docvortex_core.analyzers.native.pdf.table_materialization import recover_table_result
from rapid_doc._vendor.docvortex_core.analyzers.pdf import prepare_table_page, recover_table_region
from rapid_doc._vendor.docvortex_core.document.pdf import PDFDocument
from test_native_pdf_table import _char_items, _grid_rules


def test_indented_tail_preserves_sources_and_requires_edge_evidence():
    glyphs = [
        NativeTableGlyph(0, 0, "额", (4, 16, 9, 25), 0, origin=(4, 23)),
        NativeTableGlyph(1, 1, "成", (14, 4, 19, 13), 0, origin=(14, 11)),
        NativeTableGlyph(2, 2, "交", (19, 4, 24, 13), 0, origin=(19, 11)),
    ]
    def order(width):
        return [i for _, i in build_cell_text_parts(glyphs, 9, cell_bbox=(0, 0, width, 30)) if i is not None]

    assert order(26) == [1, 2, 0]
    glyphs.append(NativeTableGlyph(3, 3, "度", (9, 16, 14, 25), 0, origin=(9, 23)))
    assert order(26) == [1, 2, 0, 3]
    glyphs.pop()
    assert order(60) == [0, 1, 2]
    assert all(g.visual_row == 0 for g in glyphs)
    glyphs[0] = replace(glyphs[0], bbox=(4, 16, 9, 21))
    assert order(26) == [0, 1, 2]
    glyphs[0] = replace(glyphs[0], bbox=(4, 16, 9, 25), origin=None)
    assert order(26) == [0, 1, 2]


@pytest.mark.parametrize("top", [30, 50], ids=["superscript", "subscript"])
def test_same_size_right_script_stays_in_one_row(top: int) -> None:
    """正文右侧的单字上下标即使与正文等高，也不能拆成独立行。"""
    glyphs = [
        NativeTableGlyph(0, 0, "项", (10, 40, 20, 50), 0, origin=(10, 49)),
        NativeTableGlyph(1, 1, "目", (20, 40, 30, 50), 0, origin=(20, 49)),
        NativeTableGlyph(2, 2, "1", (30, top, 36, top + 10), 0, origin=(30, top + 9)),
    ]
    assert cell_text_rows(glyphs, 10)[0] == [glyphs]


def test_wrapped_decimal_is_not_a_subscript() -> None:
    """用财报中相同的相对基线距离模拟末位右对齐折行，核对带样式的最终 HTML。"""
    chars = _char_items(
        [
            ("一、上", (4, 2, 28, 11)),
            ("年期末", (4, 12, 28, 21)),
            ("余额", (4, 22, 20, 29)),
            ("95,419.0", (60, 5, 96, 17)),
            ("0", (91.5, 15.3, 96, 27.3)),
            ("合计", (5, 40, 15, 49)),
            ("95,419.00", (55, 38, 96, 50)),
        ]
    )
    tight, origins = {}, {}
    for char in chars:
        x, y, right, bottom = char["bbox"]
        idx = char["char_idx"]
        origins[idx] = char["origin"] = (x, bottom - 3.4)
        tight[idx] = char["tight_bbox"] = (x + 0.3, y + 2.4, right - 0.3, bottom - 3.3)
    table = NativeTableInput((0, 0, 100, 60), (100, 60), 0, chars, _grid_rules())
    html, result = recover_table_result(table, tight, origins)
    assert result.cells[1].content == "95,419.00"
    assert "<td>一、上年期末余额</td><td>95,419.00</td>" in html


def test_unproven_line_break_keeps_the_original_group() -> None:
    """真实上标和缺失基线均不能仅凭字框分成两行。"""
    base = NativeTableGlyph(0, 0, "A", (10, 40, 20, 50), 0, origin=(10, 49))
    exponent = NativeTableGlyph(1, 1, "2", (20, 34, 26, 40), 0, origin=(20, 40))
    assert build_cell_text([base, exponent], 10) == "A2"
    # 接近正文高度的上下标仍挂在正文右侧，并未回到已有字列。
    assert build_cell_text([base, replace(exponent, bbox=(20, 33, 27, 40))], 10) == "A2"
    assert build_cell_text([base, replace(exponent, bbox=(20, 48, 27, 55), origin=(20, 57))], 10) == "A2"
    unknown = replace(exponent, origin=None, bbox=(10, 52, 20, 62))
    assert cell_text_rows([base, unknown], 10)[0] == [[base, unknown]]


@pytest.mark.parametrize(
    ("base", "base_size", "size", "exponent_y", "amount_y"),
    [
        ("10", 10, 7, 134, 129),
        ("10", 10, 8, 134, 129),
        ("2", 10, 9, 134, 129),
        ("2", 10, 10, 134, 129),
        ("2", 10, 9, 137, 131),
        ("2", 10, 10, 137, 131),
        ("2", 7, 7, 134, 129),
        ("2", 7.5, 7.5, 134, 129),
        ("2", 8, 8, 134, 129),
    ],
)
def test_side_by_side_exponent_stays_attached(base: str, base_size: float, size: float, exponent_y: int, amount_y: int) -> None:
    """相邻列居中文字会把底数与双位指数连成一组，格内仍应保留行内上标。"""
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(200, 200))
    canvas.grid([20, 100, 180], [40, 100, 160])
    canvas.setFont("Helvetica", base_size)
    canvas.drawString(35, 125, base)
    exponent_x = 35 + canvas.stringWidth(base)
    canvas.setFont("Helvetica", size)
    canvas.drawString(exponent_x, exponent_y, "12")
    canvas.setFont("Helvetica", 10)
    canvas.drawString(120, amount_y, "Amount")
    canvas.drawString(35, 65, "Value")
    canvas.drawString(120, 65, "Total")
    canvas.save()
    with PDFDocument(stream.getvalue()) as doc:
        result = recover_table_region(prepare_table_page(doc[0]), (20, 40, 180, 160))
    assert result is not None and f"<td>{base}<sup>12</sup></td>" in result.html
    assert f"<td>12{base}</td>" not in result.html
