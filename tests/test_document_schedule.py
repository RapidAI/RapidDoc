from pathlib import Path
from types import SimpleNamespace
from threading import Event

import pytest

from rapid_doc import RapidDoc
from rapid_doc.backend.pipeline.batch_analyze import BatchAnalyze


@pytest.mark.parametrize("options", [
    {"max_workers": 0}, {"max_workers": True}, {"pipeline_parallel": 1},
    {"pipeline_parallel": "false"},
])
def test_invalid_schedule(options):
    with pytest.raises(ValueError):
        RapidDoc(**options)


def test_office_batch_preserves_input_order():
    root = Path(__file__).parent / "migration" / "inputs"
    paths = [root / f"synthetic.{ext}" for ext in ("pptx", "docx", "xlsx", "docx")]
    serial = RapidDoc()(paths)
    parallel = RapidDoc(max_workers=2)(paths)
    assert len(parallel) == len(serial)
    for result, reference in zip(parallel, serial):
        assert result.markdown == reference.markdown
        assert result.middle_json == reference.middle_json
        assert result.content_list_json == reference.content_list_json
        assert result.images == reference.images


@pytest.mark.parametrize("device,parallel,retry,expected", [
    ("cuda", "auto", False, True), ("cuda", False, False, False),
    ("cuda", "auto", True, False), ("cpu", "auto", False, False),
    ("cpu", True, False, True),
])
def test_formula_and_detection_dependencies(device, parallel, retry, expected):
    analyzer = BatchAnalyze(None, 1, True, False, pipeline_parallel=parallel)
    analyzer.model = SimpleNamespace(device=device, ocr_model=None, formula_model=None)
    started, detected, finished = Event(), Event(), Event()

    def formula(_):
        started.set()
        if expected:
            assert detected.wait(5)
        finished.set()

    def detect(*_):
        assert started.wait(5)
        assert finished.is_set() != expected
        detected.set()

    analyzer._run_formula_recognition = formula
    analyzer._run_traditional_ocr = detect
    formulas = [{"inline_retry_context": True} if retry else {}]
    analyzer._run_formula_and_ocr(formulas, [{}, {}], None, [], [])
    assert detected.is_set() and finished.is_set()
