from unittest.mock import Mock

import numpy as np
import pytest

from rapid_doc.model.table.rapid_table_self.cross_cell import reread_cross_cell


@pytest.fixture
def adjacent_cells():
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    rects = [[0, 0, 20, 20], [20, 0, 40, 20], [0, 20, 20, 40], [20, 20, 40, 40]]
    logic = [[0, 0, 0, 0], [0, 0, 1, 1], [1, 1, 0, 0], [1, 1, 1, 1]]
    boxes = [[4, 3, 36, 16], [4, 24, 15, 35], [25, 24, 36, 35]]
    texts = ['North South', 'A', 'B']
    owners = {0: (0,), 1: (2,), 2: (3,)}
    return image, rects, logic, boxes, texts, owners


@pytest.mark.parametrize('vertical', [False, True])
def test_reread_an_ocr_span_across_independent_cells(adjacent_cells, vertical):
    image, rects, logic, boxes, texts, owners = adjacent_cells
    if vertical:
        rects = np.asarray(rects)[:, [1, 0, 3, 2]]
        logic = np.asarray(logic)[:, [2, 3, 0, 1]]
        boxes = np.asarray(boxes)[:, [1, 0, 3, 2]]
    ocr = Mock()
    ocr.ocr.return_value = [[('North', .99), ('South', .99)]]
    result = reread_cross_cell(image, rects, logic, boxes, texts, owners, ocr)
    assert {cell: text for cell, (_, text, _) in result[0].items()} == {0: 'North', 1: 'South'}


def test_visible_separator_also_confirms_the_split(adjacent_cells, monkeypatch):
    image, rects, logic, boxes, texts, owners = adjacent_cells
    owners.pop(2)
    monkeypatch.setattr(
        "rapid_doc.model.table.table_evidence._raster_lines",
        lambda image, em: iter([(0, 20, 0, 20)]),
    )
    ocr = Mock()
    ocr.ocr.return_value = [[('North', .99), ('South', .99)]]
    result = reread_cross_cell(image, rects, logic, boxes, texts, owners, ocr)
    assert list(result[0]) == [0, 1]


@pytest.mark.parametrize('reason', ['merged', 'occupied', 'unsupported', 'protected', 'different'])
def test_keep_original_when_reread_is_unsafe(adjacent_cells, reason):
    image, rects, logic, boxes, texts, owners = adjacent_cells
    ocr = Mock()
    ocr.ocr.return_value = [[('North', .99), ('East', .99)]]
    protected = 0
    if reason == 'merged':
        logic[0][3] = 1
    elif reason == 'occupied':
        boxes.append([25, 3, 33, 16])
        texts.append('C')
        owners[3] = (1,)
    elif reason == 'unsupported':
        owners.pop(2)
    elif reason == 'protected':
        protected = len(texts)
    result = reread_cross_cell(image, rects, logic, boxes, texts, owners, ocr, protected_token_count=protected)
    assert result == {}
    assert ocr.ocr.called == (reason == 'different')
