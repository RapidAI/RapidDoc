import numpy as np
import pytest

from rapid_doc.backend.pipeline.page_orientation import restore_model_coordinates, restore_page_coordinates
from rapid_doc.model.layout.rapid_layout_self.model_handler.pp_doclayout.v4 import decode_v4, page_quarter_turns


def test_v4_decodes_order_and_quads_per_page():
    images = [np.zeros((60, 100, 3), dtype=np.uint8) for _ in range(2)]
    rows = np.array([
        [0, .93, 51, 10, 90, 12, 90, 24, 51, 22],
        [0, .80, -1, 10, 35, 12, 35, 26, -1, 23],
        [0, .20, 65, 26, 90, 26, 90, 48, 65, 48],
    ], dtype=np.float32)
    queries = np.array([[0, 1], [1, 0]], dtype=np.int64)
    relative = np.array([[[0, 2], [-2, 0]], [[0, 0], [0, 0]]], dtype=np.float32)
    successor = np.array([[[-1, -1], [4, -1]], [[-1, -1], [-1, -1]]], dtype=np.float32)
    outputs = (rows, np.array([2, 1], dtype=np.int32), queries, relative, successor, np.zeros((2, 5)))

    page, empty = decode_v4(outputs, images, ["text"], .3, "auto")
    assert page.boxes == [[0, 10, 35, 26], [51, 10, 90, 24]]
    assert page.polygon_points[0] == [[0, 10], [35, 12], [35, 26], [0, 23]]
    assert page.orders == [0, 1]
    assert empty.boxes == []
    assert decode_v4(outputs, images, ["text"], .3, "rect")[0].polygon_points is None


@pytest.mark.parametrize(("roll", "confidence", "expected"), [
    (91, .94, 3), (-91, .98, 1), (179, .95, 2), (90, .89, 0), (8, .99, 0),
])
def test_v4_only_corrects_confident_quarter_turns(roll, confidence, expected):
    assert page_quarter_turns([roll, confidence, 0, 0, 0]) == expected


@pytest.mark.parametrize(("turns", "bbox", "point"), [
    (1, [72, 12, 96, 43], [96, 12]),
    (2, [57, 32, 88, 56], [88, 56]),
    (3, [4, 17, 28, 48], [4, 48]),
])
def test_rotated_page_restores_shared_boxes_and_quads_once(turns, bbox, point):
    shared = {"bbox": [12, 4, 43, 28], "polygon_points": [[12, 4]]}
    page = {"preproc_blocks": [shared], "para_blocks": [shared]}
    restore_page_coordinates(page, (100, 60), turns)
    assert page["page_size"] == [100, 60]
    assert shared["bbox"] == bbox
    assert shared["polygon_points"] == [point]


def test_rotated_debug_model_defines_boxes_in_source_pixels():
    page = {
        "page_info": {"width": 100, "height": 60, "_layout_quarter_turns": 1},
        "layout_dets": [{
            "poly": [12, 4, 43, 4, 43, 28, 12, 28],
            "polygon_points": [[12, 4], [43, 4], [43, 28], [12, 28]],
        }],
    }
    restore_model_coordinates(page)
    assert page["page_info"] == {"width": 100, "height": 60}
    assert page["layout_dets"][0]["poly"] == [72, 12, 96, 12, 96, 43, 72, 43]
    assert page["layout_dets"][0]["polygon_points"][0] == [96, 12]
