import pytest
from openpyxl import Workbook
from rapid_doc._vendor.docvortex_core.analyzers.native.office.spreadsheet.region_discovery import ConnectedRegion

from rapid_doc._vendor.docvortex_core.analyzers.native.office.xlsx.xlsx_converter import (
    LegacyOfficeResourceLimitError, XlsxConverter,
)


def test_chart_ranges_are_checked_before_expansion():
    sheet = Workbook().active
    converter = XlsxConverter()
    converter._iter_chart_reference_formulas = lambda chart: chart
    axes = converter._collect_chart_source_axes
    assert axes(sheet, ["Sheet!A1:A3", "Sheet!C2:C4"]) == ([0, 1, 2, 3], [0, 2])
    assert axes(sheet, ["Sheet!A1:XFE1"]) is None
    with pytest.raises(LegacyOfficeResourceLimitError):
        axes(sheet, ["Sheet!A1:XFD1048576"])
    assert not sheet._cells


def test_empty_cells_do_not_inflate_sheet():
    sheet = Workbook().active
    converter = XlsxConverter()
    cell = converter._build_excel_cell(sheet, 0, 0, 100, 5)
    assert not cell.text
    assert not sheet._cells


def test_sparse_sheet_and_clipped_merge():
    sheet = Workbook().active
    sheet["B2"] = "head"
    sheet.merge_cells("B2:F6")
    sheet["XFD1048576"] = "end"
    before = len(sheet._cells)
    converter = XlsxConverter()
    tables = converter._find_data_tables_with_gap_raw(sheet, 1)
    assert [(t.num_rows, t.num_cols) for t in tables] == [(5, 5), (1, 1)]
    assert len(sheet._cells) == before
    region = ConnectedRegion(frozenset({(1, 1)}), 1, 2, 1, 3)
    table = converter._materialize_region(sheet, region, converter._get_merged_cell_lookup(sheet))
    assert [(c.text, c.row_span, c.col_span) for c in table.data] == [("head", 2, 3)]
