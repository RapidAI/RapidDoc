"""Current Python and Rust share these examples independently of migration goldens."""

import json
from pathlib import Path

import pytest

from rapid_doc._vendor.docvortex_core.analyzers.native.pdf import table_materialization
from rapid_doc._vendor.docvortex_core.analyzers.native.pdf._table_recovery import (
    contracts as types,
    engine,
)
from rapid_doc._vendor.docvortex_core.analyzers.native.pdf.models import (
    PDFPathInfo,
    _AxisLine,
    _PageSource,
    _TableCandidate,
)
from rapid_doc._vendor.docvortex_core.analyzers.native.pdf.table_text_styles import (
    _render_styled_cell,
    render_native_table_html_with_scripts,
)


@pytest.fixture
def cases():
    path = Path(__file__).parent / "fixtures/native-table-spacing.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _box(row):
    return dict(row, bbox=tuple(row["bbox"]))


def _table(data):
    return types.NativeTableInput(
        tuple(data["table_bbox"]),
        tuple(data["page_size"]),
        data["angle"],
        tuple(data["chars"]),
        tuple(types.NativeTableRule(**_box(r)) for r in data["drawing_lines"]),
        tuple(types.NativeTableRectangle(**_box(r)) for r in data["rectangles"]),
    )


def _indexed(data):
    return {int(k): v for k, v in data.items()}


def test_engine_row_spacing(cases):
    case = cases["engine"]
    table = _table(case["request"]["table_input"])
    assert engine.recover_native_pdf_table(table).html == case["html"]


def test_cell_spacing(cases):
    case = cases["cell"]
    q = case["request"]
    html = _render_styled_cell(
        types.NativeTableCell(**q["cell"]),
        [types.NativeTableGlyph(**g) for g in q["glyphs"]],
        q["median_height"],
        _indexed(q["roles"]),
        chars_by_source=_indexed(q["chars_by_source"]),
        tight_bboxes=_indexed(q["tight_bboxes"]),
        origins=_indexed(q["origins"]),
        preserve_font_styles=q["preserve_font_styles"],
    )
    assert html == case["html"]


def test_styled_tight_space(cases):
    case = cases["render"]
    q = case["request"]
    result = q["result"]
    text = result["text"]
    text["glyphs"] = tuple(types.NativeTableGlyph(**g) for g in text["glyphs"])
    text["rows"] = tuple(text["rows"])
    result["text"] = types.NativeTableText(**text)
    result["cells"] = tuple(types.NativeTableCell(**c) for c in result["cells"])
    result["diagnostics"] = tuple(result["diagnostics"])
    html = render_native_table_html_with_scripts(
        types.NativeTableResult(**result),
        _table(q["table_input"]),
        _indexed(q["tight_bboxes"]),
        _indexed(q["origins"]),
        preserve_font_styles=q["preserve_font_styles"],
    )
    assert html == case["html"]


def test_block_spacing(cases):
    case = cases["block"]
    q = case["request"]
    raw = q["source"]
    source = _PageSource(
        tuple(raw["page_size"]),
        raw["lines"],
        raw["chars"],
        [_AxisLine(**_box(r)) for r in raw["drawing_lines"]],
        path_infos=[
            PDFPathInfo(source_index=i, **_box(p))
            for i, p in enumerate(raw["path_infos"])
        ],
        page_index=raw["page_index"],
    )
    (candidate,) = q["candidates"]
    candidate["line_indices"] = set(candidate["line_indices"])
    candidate["local_bbox"] = tuple(candidate["local_bbox"])
    tables, *_ = table_materialization._materialize_table_blocks(
        source,
        [_TableCandidate(**_box(candidate))],
        tight_bboxes={},
        origins={},
        calibrated_char_bboxes=None,
    )
    assert [t["content"] for t in tables] == [case["html"]]
