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
