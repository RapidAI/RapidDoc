"""Compare formula conflict diagnostics for the same native layout in both engines."""

import json

import pytest
from rapid_doc_rust import legacy_pipeline_json

from rapid_doc.model.docvortex_adapter import docvortex_embedded_formula_diagnostics


@pytest.mark.parametrize(("kind", "expected"), [("inline", 2), ("crops", 3), ("detached", 0), ("duplicate", 0)])
def test_formula_conflict_parity(kind, expected):
    body = {
        "type": "text", "bbox": [0.10, 0.20, 0.90, 0.52],
        "lines": [{"bbox": [0.36, y, 0.90, y + 0.02]} for y in (0.25, 0.35, 0.45)],
    }
    count = 3 if kind == "crops" else 2
    x0 = 0.27 if kind == "crops" else 0.10
    x1 = 0.30 if kind == "detached" else 0.36
    equations = [
        {"type": "equation", "bbox": [x0, y, x1, y + 0.03]}
        for y in (0.25, 0.35, 0.45)[:count]
    ]
    if kind == "duplicate":
        equations = [equations[0]] * 3
    blocks = [body, *equations]
    reference = docvortex_embedded_formula_diagnostics(blocks)
    result = json.loads(legacy_pipeline_json("native_pdf_layout_diagnostics", json.dumps({"blocks": blocks})))
    assert result == json.loads(json.dumps(reference))
    assert [item["formula_count"] for item in result] == ([expected] if expected else [])


def test_native_inline_formula_diagnostic_matches_real_page_geometry():
    # Normalized geometry from review_129.pdf. The four in-paragraph crops
    # are inline expressions, while the surrounding crops are display equations.
    body = {"type": "text", "bbox": [0.088, 0.138, 0.912, 0.232], "lines": [
        {"bbox": bbox} for bbox in (
            [0.088, 0.138, 0.884, 0.154], [0.088, 0.158, 0.120, 0.174],
            [0.148, 0.158, 0.664, 0.174], [0.694, 0.158, 0.912, 0.174],
            [0.088, 0.178, 0.331, 0.193], [0.520, 0.178, 0.912, 0.193],
            [0.088, 0.197, 0.912, 0.213], [0.088, 0.217, 0.113, 0.232],
        )
    ]}
    equations = [{"type": "equation", "bbox": bbox} for bbox in (
        [0.086, 0.067, 0.353, 0.112], [0.125, 0.154, 0.149, 0.176],
        [0.086, 0.246, 0.262, 0.296], [0.337, 0.175, 0.521, 0.196],
        [0.669, 0.162, 0.695, 0.176], [0.887, 0.142, 0.913, 0.156],
    )]

    expected = [{"bbox": body["bbox"], "formula_count": 4, "line_count": 6}]
    blocks = [body, *equations]
    reference = json.loads(json.dumps(docvortex_embedded_formula_diagnostics(blocks)))
    assert reference == expected
    actual = legacy_pipeline_json("native_pdf_layout_diagnostics", json.dumps({"blocks": blocks}))
    assert json.loads(actual) == expected
