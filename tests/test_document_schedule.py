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


def test_documents_run_concurrently_in_input_order(monkeypatch, tmp_path):
    engine = RapidDoc(max_workers=2)
    second = Event()
    paths = [tmp_path / name for name in ("a.pdf", "b.pdf", "c.pdf")]
    for path in paths:
        path.write_bytes(path.name.encode())

    def parse(*, name, pdf_bytes, lang, formula_enable, **kw):
        assert not formula_enable
        if name == "a":
            assert second.wait(5)
        elif name == "b":
            second.set()
        return name, pdf_bytes, lang

    monkeypatch.setattr(engine, "_parse_pipeline_document", parse)
    langs = ["en", "ch", "fr"]
    assert engine(iter(paths), lang=langs, formula_enable=False) == [
        (p.stem, p.name.encode(), lang) for p, lang in zip(paths, langs)
    ]
    assert engine([]) == []
    with pytest.raises(ValueError, match="length"):
        engine(paths, lang=["en"])


@pytest.mark.parametrize("reason", ["name", "writer", "model", "stream"])
def test_conflicting_documents_stay_on_caller(monkeypatch, tmp_path, reason):
    from io import BytesIO
    from threading import current_thread

    caller = current_thread()
    paths = [tmp_path / "a.pdf", tmp_path / "b.pdf"]
    for path in paths:
        path.write_bytes(b"pdf")
    options = {}
    if reason == "name":
        paths[1] = paths[0]
        options["output_dir"] = tmp_path
    elif reason == "writer":
        options["md_writer"] = object()
    elif reason == "model":
        options["ocr_config"] = {"custom_model": object()}
    else:
        stream = BytesIO(b"pdf")
        stream.name = "a.pdf"
        paths = [stream, stream]

    def parse(*, pdf_bytes, **kwargs):
        assert current_thread() is caller
        return pdf_bytes

    engine = RapidDoc(max_workers=2, **options)
    monkeypatch.setattr(engine, "_parse_pipeline_document", parse)
    assert engine(paths) == [b"pdf", b"pdf"]


def test_document_exception_and_reuse(monkeypatch, tmp_path):
    engine = RapidDoc(max_workers=2)
    path = tmp_path / "ok.pdf"
    path.write_bytes(b"test")
    monkeypatch.setattr(engine, "_parse_pipeline_document", lambda **kw: kw["name"])
    with pytest.raises(FileNotFoundError):
        engine([path, tmp_path / "missing.pdf"])
    assert engine([path, path]) == ["ok", "ok"]
    assert engine(path) == "ok"


@pytest.mark.parametrize("workers", [1, 2])
def test_page_windows_never_mix_documents(monkeypatch, tmp_path, workers):
    import rapid_doc.main as sdk
    from rapid_doc.cli import common

    engine = RapidDoc(max_workers=workers, pdf_pages_batch=2)
    paths = [tmp_path / "a.pdf", tmp_path / "b.pdf"]
    for path in paths:
        path.write_bytes(path.stem.encode())
    monkeypatch.setattr(common, "convert_pdf_bytes_to_bytes_by_pypdfium2", lambda data, *_: data)

    def analyze(files, languages, *, start_page_id, pdf_pages_batch, **kw):
        assert len(files) == len(languages) == 1
        assert pdf_pages_batch == 2 and start_page_id in (0, 2)
        pages = [0, 1] if start_page_id == 0 else [2]
        done = files == [b"b"] or start_page_id == 2
        return [pages], [[]], [[]], languages, [True], [done]

    def merge(pages, *args, batch_idx, **kw):
        assert batch_idx == pages[0] // 2
        return {"pdf_info": pages.copy()}

    monkeypatch.setattr(sdk, "pipeline_doc_analyze", analyze)
    monkeypatch.setattr(sdk, "pipeline_result_to_middle_json", merge)
    monkeypatch.setattr(engine, "_build_pipeline_output", lambda **kw: kw["middle_json"]["pdf_info"])
    assert engine(paths) == [[0, 1, 2], [0, 1]]


def test_table_image_ties_ignore_random_placeholder():
    from rapid_doc.model.table.rapid_table_self.table_structure.lynxtsr.grid import order_text

    for placeholder in ("01234567-1234-4123-8123-123456789abc", "fedcba98-1234-4123-8123-123456789abc"):
        image = {"text": placeholder, "bbox": [849, 495, 950, 556]}
        text = {"text": "Mrs", "bbox": [849, 498, 953, 555]}
        assert order_text([text, image]) == placeholder + " Mrs"
        assert order_text([image, text]) == placeholder + " Mrs"
        assert order_text([text, dict(image, bbox=text["bbox"])]) == placeholder + " Mrs"


def test_table_text_ties_keep_original_ordering():
    from rapid_doc.model.table.rapid_table_self.table_structure.lynxtsr.grid import order_text

    assert order_text([{"bbox": [0, 0, 12, 10], "text": "V"},
                       {"bbox": [0, 1, 10, 11], "text": "00"}]) == "00 V"


def test_pdf_windows_open_and_create_under_shared_lock(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from io import BytesIO
    from threading import Barrier

    from reportlab.pdfgen.canvas import Canvas
    from rapid_doc.cli import common

    inputs = []
    for name in ("a", "b"):
        buf = BytesIO()
        pdf = Canvas(buf)
        pdf.drawString(30, 30, name)
        pdf.save()
        inputs.append(buf.getvalue())

    lock = common.PyPDFium2Parser.lock
    document = common.pdfium.PdfDocument
    calls = []

    def guarded(fn):
        def call(*args, **kwargs):
            assert getattr(lock._local, "depth", 0) > 0
            calls.append(fn)
            return fn(*args, **kwargs)
        return call

    tracked = guarded(document)
    tracked.new = guarded(document.new)
    monkeypatch.setattr(common, "pdfium", SimpleNamespace(PdfDocument=tracked))
    ready = Barrier(2)

    def extract(data):
        ready.wait(timeout=10)
        return common.convert_pdf_to_bytes_by_pypdfium2(data)

    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs = list(pool.map(extract, inputs))
    assert calls == [document, document.new] * 2
    assert all(data.startswith(b"%PDF") and done for data, done in outputs)
