from types import SimpleNamespace

import pytest

from rapid_doc.backend.pipeline.batch_analyze import BatchAnalyze, ModelType
from rapid_doc.backend.utils.utils import filter_overlap_boxes
from rapid_doc.utils.enum_class import CategoryId


def table(x, r):
    return {
        "original_label": "table", "category_id": CategoryId.TableBody,
        "poly": [x, 0, r, 0, r, 100, x, 100],
    }


@pytest.mark.parametrize("edge,split", [(48, True), (50, False), (35, False), (55, False)])
def test_distinguish_independent_tables_from_slices(edge, split):
    parent = table(0, 100)
    children = [table(0, edge), table(100-edge, 100)]
    for boxes in ([parent, *children], [*children, parent]):
        assert filter_overlap_boxes(boxes, False) == (children if split else [parent])


@pytest.mark.parametrize("model_type,keep_parent", [
    (ModelType.PP_DOCLAYOUTV2, False),
    (ModelType.PP_DOCLAYOUTV4, True),
])
def test_default_filter_uses_layout_model_version(model_type, keep_parent):
    parent = table(0, 100)
    children = [table(0, 48), table(52, 100)]
    layout = SimpleNamespace(model_type=model_type, batch_predict=lambda *args, **kwargs: [[parent, *children]])
    batch = BatchAnalyze.__new__(BatchAnalyze)
    batch.model = SimpleNamespace(layout_model=layout)
    batch.layout_base_batch_size = 1
    batch.formula_enable = False
    batch.seal_enable = False
    batch.table_enable = True
    batch.use_custom_ocr = False
    batch.use_det_mode = "ocr"
    page = {}
    result = batch._run_layout_detection([None], [page], [1.0])
    assert result == ([[parent]] if keep_parent else [children])
    assert page.get("_layout_preserve_v4_regions", False) is keep_parent
