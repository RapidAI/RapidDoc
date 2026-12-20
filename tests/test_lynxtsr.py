import os
from unittest.mock import Mock

import numpy as np
import onnxruntime as ort
import pytest

from rapid_doc.model.table.rapid_table_self import ModelType, RapidTable, RapidTableInput
from rapid_doc.model.table.rapid_table_self.table_structure.lynxtsr.grid import build_cells, order_text
from rapid_doc.model.table.rapid_table_self.table_structure.lynxtsr.main import _CudaFeatureBindings
from rapid_doc.model.table.rapid_table_self.table_structure.lynxtsr.reread import refine_cell_text
from rapid_doc.model.table.rapid_table_self.table_structure.table_transformer.main import cells_to_result, ocr_to_tokens


def test_standalone_table_defaults():
    from rapid_doc.model.table.rapid_table_self.main import parse_args

    assert RapidTableInput().model_type == ModelType.LYNXTSR
    assert parse_args(["table.png"]).model_type == "lynxtsr"
    assert parse_args(["table.png", "-m", "slanet_plus"]).model_type == "slanet_plus"


def test_merged_cell_preserves_grid_text_and_ocr_assignment():
    grid = np.array([[0, 1], [2, 3]])
    tokens = [
        {"line_num": 4, "bbox": [34, 4, 49, 12], "text": "A & B"},
        {"line_num": 7, "bbox": [5, 26, 22, 33], "text": "C"},
    ]
    edges = [0, 25, 50]
    assignments = []
    markup, boxes, logical = cells_to_result(build_cells(grid, edges, edges, tokens), (50, 50), assignments)
    assert markup == '<table><tr><td rowspan="2" colspan="2">A &amp; B C</td></tr><tr></tr></table>'
    assert boxes.tolist() == [[0, 0, 50, 50]]
    assert logical.tolist() == [[0, 1, 0, 1]]
    assert assignments == [{4: [0], 7: [0]}]


def test_lynxtsr_low_level_accepts_ocr_and_empty_crop_ocr(monkeypatch):
    recognizer = Mock(return_value=(["<table></table>"] * 2, [[], []], [[], []]))
    monkeypatch.setattr(RapidTable, "_init_table_structer", lambda _: recognizer)
    engine = RapidTable(RapidTableInput(model_type="lynxtsr", model_dir_or_path="ignored", use_ocr=False))
    assert engine.cfg.model_type == ModelType.LYNXTSR
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    ocr = [[[[1, 1], [10, 1], [10, 10], [1, 10]]], ["text"], [1.0]]
    result = engine([image, image], [ocr, None], batch_size=2, collect_evidence=True)
    assert len(result.pred_htmls) == 2
    assert recognizer.call_args.args[1] == [ocr, None]
    assert recognizer.call_args.kwargs["token_cells"] is result.token_cells


def test_lynxtsr_splits_crossing_text_and_rereads_only_empty_cells_with_ink():
    image = np.full((60, 100, 3), 255, dtype=np.uint8)
    image[10:17, 12:22] = image[10:17, 68:78] = image[40:47, 12:22] = 0
    rows, cols = [0, 30, 60], [0, 50, 100]
    grid = np.zeros((2, 2), dtype=np.int64)
    ocr = [[[[7, 6], [84, 6], [84, 21], [7, 21]]], ["A B"], [0.95]]
    cells = build_cells(grid, rows, cols, ocr_to_tokens(ocr))
    reader = Mock()
    reader.ocr.side_effect = [[[('A', 0.9), ('B', 0.9)]], [[('C', 0.9)]]]
    refine_cell_text(image, cells, rows, cols, ocr, reader)
    assignments = []
    html, _, _ = cells_to_result(cells, (100, 60), assignments)
    assert html == '<table><tr><td>A</td><td>B</td></tr><tr><td>C</td><td></td></tr></table>'
    assert assignments == [{0: [0, 1]}]
    assert [len(call.args[0]) for call in reader.ocr.call_args_list] == [2, 1]


def test_lynxtsr_does_not_reread_protected_placeholder():
    image = np.full((30, 100, 3), 255, dtype=np.uint8)
    image[10:17, 12:22] = image[10:17, 68:78] = 0
    ocr = [[[[7, 6], [84, 6], [84, 21], [7, 21]]], ["placeholder"], [1.0]]
    grid = np.zeros((1, 2), dtype=np.int64)
    rows, cols = [0, 30], [0, 50, 100]
    cells = build_cells(grid, rows, cols, ocr_to_tokens(ocr))
    reader = Mock()
    refine_cell_text(image, cells, rows, cols, ocr, reader, protected_count=1)
    assert cells[0]['cell text'] == 'placeholder'
    reader.ocr.assert_not_called()


def test_cuda_binding_passes_the_same_features_to_the_head(monkeypatch):
    splitter, head = Mock(), Mock()
    allocator = Mock(side_effect=lambda *args: Mock())
    monkeypatch.setattr(ort, "OrtValue", Mock(ortvalue_from_shape_and_type=allocator))
    outputs = [Mock(), Mock()]
    head.io_binding.side_effect = outputs
    bindings = _CudaFeatureBindings(splitter, head, 2)
    split_outputs = splitter.io_binding.return_value.bind_ortvalue_output.call_args_list
    for binding, shape in zip(outputs, [(5, 6), (4, 3)]):
        boxes = np.empty((*shape, 4), dtype=np.float32)
        assert bindings.merge(boxes) is binding.copy_outputs_to_cpu.return_value
        head.run_with_iobinding.assert_called_with(binding)
        binding.bind_cpu_input.assert_called_once_with("boxes", boxes)
        head_inputs = binding.bind_ortvalue_input.call_args_list
        assert [call.args[0] for call in head_inputs] == ["f0", "f1"]
        assert [call.args[1] for call in head_inputs] == [call.args[1] for call in split_outputs[-2:]]
    assert all(call.args[2:] == ("cuda", 2) for call in allocator.call_args_list)


@pytest.mark.skipif(not os.getenv("LYNXTSR_CUDA_MODELS"), reason="requires CUDA and LynxTSR weights")
def test_cuda_binding_matches_regular_run_across_grid_sizes(monkeypatch):
    from rapid_doc.model.table.rapid_table import RapidTableModel
    from rapid_doc.model.table.rapid_table_self.table_structure.lynxtsr import glue

    monkeypatch.setenv("RAPID_DOC_DEVICE_MODE", "cuda")
    cfg = {"model_type": "lynxtsr", "model_dir_or_path": os.environ["LYNXTSR_CUDA_MODELS"]}
    impl = RapidTableModel(None, cfg).table_model.table_structure
    assert impl.cuda is not None
    rng = np.random.default_rng(42)
    size = int(glue.CANVAS)
    for rows, cols in [(5, 6), (4, 3), (9, 8), (1, 1), (6, 3), (5, 6)]:
        canvas = rng.integers(0, 256, (1, size, size, 3), dtype=np.uint8)
        *scores, f0, f1 = impl.splitter.run(None, {"canvas": canvas})
        for actual, expected in zip(impl.cuda.split(canvas), scores, strict=True):
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        boxes = glue.cell_boxes(np.linspace(0, size, cols + 1), np.linspace(0, size, rows + 1))
        reference = impl.merger.run(None, {"f0": f0, "f1": f1, "boxes": boxes})
        for actual, expected in zip(impl.cuda.merge(boxes), reference, strict=True):
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_cell_boundaries_across_rows_and_columns():
    parts = ["中华", "人民", "12.", "35", "AB-", "123", "New", "York", "1", "2"]
    for dx, dy in [(30, 0), (0, 12)]:
        spans = [{"text": text, "bbox": [i*dx, i*dy, i*dx+25, i*dy+10]}
                 for i, text in enumerate(parts)]
        assert order_text(reversed(spans)) == "中华人民 12.35 AB-123 New York 1 2"


def test_wrapped_numeric_suffixes_are_not_separate_same_line_values():
    for left, right, expected in [
        ("金额12.5", "00", "金额12.500"), ("金额12.", "50", "金额12.50"),
        ("型号12", "3", "型号123"), ("17", "32", "17 32"), ("0.35", "0.18", "0.35 0.18"),
        ("inter-", "national", "inter-national"), ("inter\u00ad", "national", "international"),
        ("https://ex.am/", "one/", "https://ex.am/one/"),
    ]:
        assert order_text([{"bbox": [0, 0, 20, 10], "text": left},
                           {"bbox": [0, 15, 20, 25], "text": right}]) == expected
    assert order_text([{"bbox": [0, 0, 20, 10], "text": "金额12.5"},
                       {"bbox": [50, 0, 70, 10], "text": "00"}]) == "金额12.5 00"

def test_lynxtsr_multirow_continuations():
    for parts, expected in [
        (["https://ex.am/", "one/", "two"], "https://ex.am/one/two"),
        (["https://ex.am/", "one/", "https://other/"], "https://ex.am/one/ https://other/"),
        (["folder/", "one/", "two"], "folder/ one/ two"),
        (["12.", "34", "56"], "12.34 56"),
        (["https://ex.am/", "one/", " two"], "https://ex.am/one/ two"),
        (["12.", "34", "0.25"], "12.34 0.25"),
        (["金额12.5", "00", "元"], "金额12.500 元"),
    ]:
        assert order_text([{"text": part, "bbox": [0, i*15, 20, i*15+10]}
                           for i, part in enumerate(parts)]) == expected
