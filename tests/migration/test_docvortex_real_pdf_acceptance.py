"""Acceptance cases with reviewed regions of the original, searchable BYD report."""

import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import pytest
from bs4 import BeautifulSoup
from rapid_doc_rust import (
    diagnose_native_table_primitives,
    merge_cross_page_tables,
    legacy_pipeline_json,
)

from rapid_doc._vendor.docvortex_core.analyzers.native.pdf._table_recovery.contracts import NativeTableInput
from rapid_doc._vendor.docvortex_core.analyzers.native.pdf._table_recovery.engine import diagnose_native_pdf_table
from rapid_doc._vendor.docvortex_core.analyzers.pdf import prepare_table_page, recover_table_region
from rapid_doc._vendor.docvortex_core.document.pdf import PDFDocument
from rapid_doc.utils.table_merge import merge_table

_REPORT = Path(__file__).resolve().parents[2] / "demo/pdfs/比亚迪财报.pdf"
_SHAREHOLDERS = (2, (56.17, 643.68, 538.02, 764.17))
_SHAREHOLDERS_CONTINUED = (3, (56.65, 72.10, 538.66, 683.38))
_BALANCE_SHEET_CONTINUED = (5, (51.30, 72.14, 533.26, 623.48))
_INCOME_STATEMENT = (6, (51.30, 115.14, 533.26, 767.26))
_INCOME_STATEMENT_CONTINUED = (7, (51.30, 72.14, 533.26, 182.40))


@pytest.fixture(scope="module")
def report():
    with PDFDocument(_REPORT.read_bytes()) as document:
        yield document


@pytest.fixture(scope="module")
def page_evidence(report):
    return {index: prepare_table_page(report[index]) for index in (2, 3, 5, 6, 7)}


def primitives(page, bbox):
    return NativeTableInput(
        bbox, page.page_size, 0, tuple(page.geometry.chars), page.drawing_lines, page.rectangles,
    )


def _as_json(data):
    return json.loads(json.dumps(asdict(data), default=list))


def _native_region(engine, page, bbox):
    if engine == "python":
        result = recover_table_region(page, bbox)
        return (result.html, result.confidence) if result else None
    request = {
        "table_input": _as_json(primitives(page, bbox)),
        "tight_bboxes": page.geometry.tight_bboxes,
        "origins": page.geometry.origins,
    }
    # The SDK's PDF table route uses a page-sized budget for full-document evidence.
    result = json.loads(legacy_pipeline_json("recover_native_pdf_table_region", json.dumps(request, default=list)))
    if result is None:
        return None
    assert "recovery_error" not in result, result.get("recovery_error")
    return result["content"], result["result"]["confidence"]


def _annotation(report, index, match, block_type):
    for line in report.get_page_lines(index):
        content = "".join(span["text"] for span in line["spans"]).strip()
        if content.startswith(match):
            return {
                "type": block_type, "bbox": list(line["bbox"]),
                "lines": [{"spans": [{"type": "text", "content": content}]}],
            }
    pytest.fail(f"Missing original PDF annotation on page {index + 1}: {match}")


def _rows(html):
    return [
        [(cell.get_text(strip=True), int(cell.get("rowspan", 1)), int(cell.get("colspan", 1)))
         for cell in row.find_all(("td", "th"), recursive=False)]
        for row in BeautifulSoup(html, "html.parser").find_all("tr")
    ]


def _table(engine, page_evidence, region, *annotations):
    index, bbox = region
    result = _native_region(engine, page_evidence[index], bbox)
    assert result is not None
    html, confidence = result
    assert confidence >= 0.9
    return {
        "type": "table", "bbox": list(bbox),
        "blocks": [
            {"type": "table_body", "bbox": list(bbox), "lines": [{"spans": [{"type": "table", "html": html}]}]},
            *annotations,
        ],
    }


def _merge(engine, first, second):
    pages = [{"para_blocks": [deepcopy(first)]}, {"para_blocks": [deepcopy(second)]}]
    if engine == "python":
        merge_table(pages)
        return pages
    return merge_cross_page_tables(pages)


def _active_tables(pages):
    return [
        (table, _rows(body["lines"][0]["spans"][0]["html"]))
        for page in pages for table in page["para_blocks"] if table["type"] == "table"
        for body in table["blocks"] if body["type"] == "table_body" and body["lines"]
    ]


@pytest.mark.parametrize("engine", ["python", "rust"])
def test_real_income_statement_continues_on_next_page(engine, report, page_evidence):
    caption = _annotation(report, 6, "2、合并利润表", "table_caption")
    footnote = _annotation(report, 7, "本期发生同一控制下企业合并", "table_footnote")
    first = _table(engine, page_evidence, _INCOME_STATEMENT, caption)
    second = _table(engine, page_evidence, _INCOME_STATEMENT_CONTINUED, footnote)
    [(table, rows)] = _active_tables(_merge(engine, first, second))
    assert len(rows) == 57
    assert all(len(row) == 3 for row in rows)
    assert [row[0][0] for row in rows].count("项目") == 1
    assert [cell[0] for cell in rows[47]] == ["6.外币财务报表折算差额", "-86,781,000.00", "-61,795,000.00"]
    assert [cell[0] for cell in rows[48]] == ["7.应收款项融资公允价值变动", "8,282,000.00", "6,599,000.00"]
    assert [cell[0] for cell in rows[-1]] == ["（二）稀释每股收益", "3.12", "1.57"]
    [merged_note] = [block for block in table["blocks"] if block["type"] == "table_footnote"]
    assert merged_note["lines"] == footnote["lines"]


@pytest.mark.parametrize("engine", ["python", "rust"])
def test_real_balance_sheet_and_income_statement_do_not_merge(engine, report, page_evidence):
    caption = _annotation(report, 6, "2、合并利润表", "table_caption")
    first = _table(engine, page_evidence, _BALANCE_SHEET_CONTINUED)
    second = _table(engine, page_evidence, _INCOME_STATEMENT, caption)
    [(_, balance), (_, income)] = _active_tables(_merge(engine, first, second))
    assert (len(balance), len(income)) == (45, 48)
    assert all(len(row) == 3 for row in balance + income)
    assert balance[-1][0][0] == "负债和所有者权益总计"
    assert income[1][0][0] == "一、营业总收入"


@pytest.mark.parametrize("engine", ["python", "rust"])
def test_real_shareholder_table_preserves_spans_and_wrapped_cells(engine, page_evidence):
    first = _table(engine, page_evidence, _SHAREHOLDERS)
    second = _table(engine, page_evidence, _SHAREHOLDERS_CONTINUED)
    [(_, rows), (_, continued)] = _active_tables([{"para_blocks": [first, second]}])
    assert (len(rows), len(continued)) == (7, 24)
    assert rows[1] == [("前10名股东持股情况（不含通过转融通出借股份）", 1, 8)]
    assert rows[2][0] == ("股东名称", 2, 1)
    assert continued[0][0] == ("融捷投资控股集团有限公司", 1, 2)
    assert [cell[0] for cell in continued[0][2:5]] == ["5.11%", "155,149,602", "0"]


@pytest.mark.parametrize("engine", ["python", "rust"])
def test_real_footnote_region_is_not_adopted_as_a_table(engine, report, page_evidence):
    note = _annotation(report, 7, "本期发生同一控制下企业合并", "table_footnote")
    page = page_evidence[7]
    bbox = tuple(note["bbox"])
    assert _native_region(engine, page, bbox) is None
    table_input = primitives(page, bbox)
    diagnostic = (diagnose_native_pdf_table(table_input) if engine == "python"
                  else diagnose_native_table_primitives(_as_json(table_input)))
    assert diagnostic["adopted"] is None
    assert diagnostic["first_rejection_gate"] == "sparse_hybrid_physical_sparse_evidence"
