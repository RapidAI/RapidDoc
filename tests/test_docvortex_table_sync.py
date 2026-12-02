from dataclasses import replace
from io import BytesIO

import pytest
from reportlab.pdfgen.canvas import Canvas

from rapid_doc._vendor.docvortex_core.analyzers.native.pdf._table_recovery import NativeTableInput, recover_native_pdf_table
from rapid_doc._vendor.docvortex_core.analyzers.native.pdf._table_recovery.contracts import NativeTableCell, NativeTableGlyph, NativeTableRule
from rapid_doc._vendor.docvortex_core.analyzers.native.pdf._table_recovery.text import build_cell_text, build_native_table_text
from rapid_doc._vendor.docvortex_core.analyzers.native.pdf._table_recovery.ruled_bands import build_paired_sparse_candidate
from rapid_doc._vendor.docvortex_core.analyzers.pdf import prepare_table_page
from rapid_doc._vendor.docvortex_core.document.pdf import PDFDocument

_LABELS = ("Station", "Meter", "Range", "Channel", "Status")
_CAPTION = "Table 1. Field measurements"
_BODY = [(f"Type {letter}\n(Site {n})", "0x1A", "0x11,0x12", "0xAB,0xAC", "0x05") for n, letter in enumerate("ABCDE", 1)]
_BODY[2] = (_BODY[2][0], "0x1A\n0x3B", "0x11,0x12\n0x21,0x22", "0xAB,0xAC\n0xBA,0xBB", "0x05")
_EXPECTED = [_LABELS, *(tuple(value.replace("\n", " ") for value in row) for row in _BODY)]


def _printed_table(font="Times-Roman", size=8, left=60, *, interleaved=True):
    """打印五条实体记录，单行居中格与双行格相错半条基线。"""
    stream = BytesIO()
    pdf = Canvas(stream, pagesize=(560, 560))
    pdf.setFont(font, size)
    top = 360
    centers = []
    right = left
    for ix, col in enumerate(zip(_LABELS, *_BODY, strict=True)):
        width = max(pdf.stringWidth(line, font, size) for cell in col for line in cell.splitlines())
        centers.append(right + width / 2)
        right += width + (1.8 if ix in (0, 3) else 0.78) * size
    right -= 0.78 * size
    pdf.drawString(left, top + 3 * size, _CAPTION)
    for x, value in zip(centers, _LABELS, strict=True):
        pdf.drawCentredString(x, top + 0.35 * size, value)
    band_height = 3.2 * size
    for r in range(6):
        pdf.line(left, top - r * band_height, right, top - r * band_height)
    for r, row in enumerate(_BODY):
        center = top - (r + 0.5) * band_height - 0.30 * size
        for x, value in zip(centers, row, strict=True):
            lines = value.splitlines() if interleaved else value.splitlines()[:1]
            for i, line in enumerate(lines):
                pdf.drawCentredString(x, center + ((len(lines) - 1) / 2 - i) * 1.48 * size, line)
    pdf.showPage()
    pdf.save()
    data = stream.getvalue()
    with PDFDocument(data) as document:
        page = prepare_table_page(document[0])
    box = (left - 0.5, 560 - top - 1.5 * size, right + 0.5, 560 - top + 5 * band_height + 0.5)
    return data, NativeTableInput(box, page.page_size, 0, tuple(page.geometry.chars), page.drawing_lines, page.rectangles)



@pytest.mark.parametrize("clipped_bottom", [False, True])
def test_interleaved_records_use_physical_bands_in_recovery(clipped_bottom):
    _, table = _printed_table()
    if clipped_bottom:
        bottom = max(rule.bbox[3] for rule in table.drawing_lines)
        table = replace(table, drawing_lines=tuple(rule for rule in table.drawing_lines if rule.bbox[3] != bottom))
    result = recover_native_pdf_table(table)
    assert result is not None
    assert (result.rows, result.cols) == (6, 5)
    assert [cell.content for cell in result.cells] == [value for row in _EXPECTED for value in row]


@pytest.mark.parametrize(("lines", "expected"), [
    (("Total", "2026"), "Total 2026"),
    (("12.", "34"), "12.34"),
    (("12", "34"), "12 34"),
    (("inter\u00ad", "national"), "international"),
    (("X-", "Y"), "X-Y"),
])
def test_native_cell_word_boundaries(lines, expected):
    glyphs = [NativeTableGlyph(i, i, line, (0, i * 16, 25, i * 16 + 7), i) for i, line in enumerate(lines)]
    assert build_cell_text(glyphs, 7) == expected


@pytest.mark.parametrize('vertical', [False, True])
def test_paired_sparse_rows_follow_their_numbered_record(vertical):
    entries = [["Item", "A", "B", "Status"]]
    for index in range(1, 4):
        entries.extend([[str(index), "18", "28", "OK"], ["", "(1.2)", "(2.4)", ""]])
    chars = tuple(
        {"char": value, "bbox": (5 + col * 32, 4 + row * 12, 15 + col * 32, 11 + row * 12)}
        for row, columns in enumerate(entries) for col, value in enumerate(columns) if value
    )
    rails = tuple(NativeTableRule((0, y - 0.25, 128, y + 0.25), 0.5, "horizontal") for y in (0, 15, 90))
    if vertical:
        rails += tuple(NativeTableRule((x - 0.25, 0, x + 0.25, 90), 0.5, 'vertical') for x in (0, 32, 64, 96, 128))
    table = NativeTableInput((0, 0, 128, 90), (128, 90), 0, chars, rails)
    text = build_native_table_text(table)
    candidate = build_paired_sparse_candidate(table, text)
    assert candidate and (candidate.rows, candidate.cols) == (4, 4)
    result = recover_native_pdf_table(table)
    assert result and (result.rows, result.cols) == (4, 4)

def test_cross_style_line_break_preserves_both_font_runs():
    from rapid_doc._vendor.docvortex_core.analyzers.native.pdf.table_text_styles import _render_styled_cell

    glyphs = [
        NativeTableGlyph(0, 0, "Header", (3, 1, 24, 8), 0),
        NativeTableGlyph(1, 1, "body", (3, 17, 24, 24), 1),
    ]
    cell = NativeTableCell(0, 0, 1, 1, (0, 0, 30, 30), "Header body", (0, 1))
    chars = {0: {"font": {"name": "Helvetica-Bold"}}, 1: {"font": {"name": "Helvetica"}}}
    assert _render_styled_cell(cell, glyphs, 7, {}, chars_by_source=chars, preserve_font_styles=True) == "<b>Header</b><br>body"

@pytest.mark.parametrize("terminal", ["32", "２"])
def test_collapsed_numbered_body_requires_ascii_values_on_every_record(terminal):
    from rapid_doc._vendor.docvortex_core.analyzers.native.pdf._table_recovery.engine import diagnose_native_pdf_table

    rows = [
        ("ID", "Chapter", "Page"), ("01", "Chapter", "31"), ("", "continued", ""),
        ("02", "Chapter", terminal), ("03", "Chapter", "33"), ("04", "Chapter", "34"),
    ]
    chars = []
    for row, values in enumerate(rows):
        for col, value in enumerate(values):
            for offset, char in enumerate(value):
                x, y = 80 * col + 8 + 3 * offset, 4 + 12 * row
                chars.append({"char": char, "char_idx": len(chars), "bbox": (x, y, x + 3, y + 7)})
    rails = tuple(NativeTableRule((0, y, 240, y + 0.25), 0.25, "horizontal") for y in (0, 14, 76))
    rails += tuple(NativeTableRule((x, 0, x + 0.25, 76), 0.25, "vertical") for x in (0, 80, 160, 240))
    table = NativeTableInput((0, 0, 240, 76.25), (240, 77), 0, tuple(chars), rails)
    result = recover_native_pdf_table(table)
    if terminal == "32":
        assert result is None
        assert diagnose_native_pdf_table(table)["first_rejection_gate"] == "collapsed_body_rows"
    else:
        assert result and (result.rows, result.cols) == (2, 3)


@pytest.mark.parametrize(("interleaved", "gate"), [
    (True, "intra_band_overlap_split"),
    (False, "unmodeled_column_corridor"),
])
def test_sparse_candidate_rejects_split_records_and_missed_corridors(interleaved, gate):
    from rapid_doc._vendor.docvortex_core.analyzers.native.pdf._table_recovery.engine import diagnose_native_pdf_table
    from rapid_doc._vendor.docvortex_core.analyzers.native.pdf._table_recovery.sparse_multiline import _build_candidate

    _, table = _printed_table(interleaved=interleaved)
    trace = {}
    assert _build_candidate(table, build_native_table_text(table), trace) is None
    assert trace["first_rejection_gate"] == gate
    if not interleaved:
        assert recover_native_pdf_table(table) is None
        assert diagnose_native_pdf_table(table)["first_rejection_gate"] == gate
