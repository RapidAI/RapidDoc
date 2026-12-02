"""Compare the table guards and header ownership using PDFs with native text."""

import json
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from runpy import run_path

import pytest
from bs4 import BeautifulSoup
from rapid_doc_rust import analyze_native_pdf, legacy_pipeline_json
from reportlab.pdfgen.canvas import Canvas

from rapid_doc.model.docvortex_adapter import analyze_docvortex_layout


_CAPTION = "Table 1. Measurements from field stations"
_LABELS = ("Site", "Status", "Rise", "Drop", "Result")
_DATA = ("North", "Checked", "0xAF", "0x2,0x3", "0X0F")


def _header_pdf(kind):
    stream = BytesIO()
    pdf = Canvas(stream, pagesize=(560, 560))
    left, rail, em, width = 90, 360, 9, 280
    edges = [left + width * part for part in (0, 0.19, 0.43, 0.61, 0.83, 1)]
    centers = [(a + b) / 2 for a, b in zip(edges, edges[1:])]
    pdf.setLineWidth(0.4)
    for i in range(5):
        pdf.line(left, rail - i * 1.8 * em, edges[-1], rail - i * 1.8 * em)
    for x in edges:
        pdf.line(x, rail - 4 * 1.8 * em, x, rail)
    pdf.setFont("Helvetica", em)
    pdf.drawString(left, rail + 2.9 * em, _CAPTION)
    if kind in ("labels", "hex-record"):
        preceding = _LABELS if kind == "labels" else ("East", *_DATA[1:])
        for x, value in zip(centers, preceding, strict=True):
            pdf.drawCentredString(x, rail + 0.35 * em, value)
    else:
        pdf.drawString(left, rail + 0.35 * em, "Table 2. Comparative results for the supervised fields")
    for row, site in enumerate(("North", "Ridge", "South", "Coast")):
        for x, value in zip(centers, (site, *_DATA[1:]), strict=True):
            pdf.drawCentredString(x, rail - (1.1 + row * 1.8) * em, value)
    pdf.drawString(left, rail - 9.6 * em, "Text resumes after the table.")
    pdf.save()
    return stream.getvalue()


@pytest.mark.parametrize("kind", ["labels", "hex-record", "caption"])
@pytest.mark.parametrize("engine", ["python", "rust"])
def test_preceding_row_only_moves_confirmed_labels_into_table(kind, engine):
    data = _header_pdf(kind)
    page = analyze_docvortex_layout(data)[0] if engine == "python" else analyze_native_pdf(data)["pages"][0]
    [table] = [block for block in page if block["type"] == "table"]
    rows = [tuple(cell.get_text() for cell in row.select("td"))
            for row in BeautifulSoup(table["content"], "html.parser").select("tr")]
    other_text = " ".join(span["content"] for block in page if block["type"] != "table"
                          for span in block.get("content", []) if isinstance(span, dict) and "content" in span)
    assert _CAPTION in other_text
    if kind == "labels":
        assert rows[0] == _LABELS
        assert rows[1] == _DATA
        assert len(rows) == 5
        assert "Site Status Rise Drop Result" not in other_text
    else:
        assert rows[0] == _DATA
        assert len(rows) == 4
        assert ("East" if kind == "hex-record" else "Table 2.") in other_text


@pytest.mark.parametrize(("interleaved", "gate"), [
    (True, "intra_band_overlap_split"),
    (False, "unmodeled_column_corridor"),
])
def test_rust_sparse_candidate_and_production_arbitration(interleaved, gate):
    cases = run_path(str(Path(__file__).resolve().parents[1] / "test_docvortex_table_sync.py"))
    _, table = cases["_printed_table"](interleaved=interleaved)
    table = asdict(table)
    text = json.loads(legacy_pipeline_json("build_native_table_text", json.dumps(table, default=list)))
    built = json.loads(legacy_pipeline_json(
        "generate_native_table_multiline_candidates", json.dumps({"table_input": table, "text": text}, default=list),
    ))
    assert built["diagnostics"][0]["first_rejection_gate"] == gate
    result = json.loads(legacy_pipeline_json(
        "evaluate_native_table_primitives", json.dumps({"table_input": table}, default=list),
    ))
    if interleaved:
        assert (result["selected"]["rows"], result["selected"]["cols"]) == (6, 5)
    else:
        assert result["selected"] is None
        assert result["first_rejection_gate"] == gate
