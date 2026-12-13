import numpy as np
import pytest

from rapid_doc.backend.pipeline.page_orientation import restore_model_coordinates, restore_page_coordinates
from rapid_doc.model.layout.rapid_layout_self.model_handler.pp_doclayout.v4 import decode_v4, page_quarter_turns


# Class order stored in the V4 ONNX character metadata.
V4_LABELS = [
    "abstract", "algorithm", "aside_text", "chart", "content", "display_formula", "doc_title",
    "figure_title", "footer", "footer_image", "footnote", "formula_number", "header", "header_image",
    "image", "inline_formula", "number", "paragraph_title", "reference", "reference_content",
    "seal", "table", "text", "vertical_text", "vision_footnote",
]


@pytest.mark.parametrize("shape", ["auto", "rect"])
def test_v4_invalid_rows_rounding_and_empty_selection(shape):
    image = np.zeros((40, 60, 3), dtype=np.uint8)
    rows = np.array([
        [0, .8, -1, 1.5, 62, 1.5, 62, 8.5, -1, 8.5],
        [0, .5, 1, 10, 20, 10, 20, 20, 1, 20],
        [.5, .9, 1, 10, 20, 10, 20, 20, 1, 20],
        [0, .9, 1, 10, 20, 10, 20, 20, 1, np.inf],
        [np.nan, .9, 1, 10, 20, 10, 20, 20, 1, 20],
        [0, .9, 1, 1, 1, 1, 1, 1, 1, 1],
    ], dtype=np.float32)
    n = len(rows)
    matrix = np.zeros((1, n, n), np.float32)
    args = (np.arange(n)[None], matrix, matrix, np.zeros((1, 5)))
    page, = decode_v4((rows, np.array([n]), *args), [image], ["text"], {0: .5}, shape)
    assert page.boxes == [[0, 2, 60, 8]]
    if shape == "rect":
        assert page.polygon_points is None
    else:
        assert page.polygon_points == [[[0, 1.5], [60, 1.5], [60, 8.5], [0, 8.5]]]
    empty, = decode_v4((rows[-1:], np.array([1]), *args), [image], ["text"], .5, shape)
    assert empty.boxes == []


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


def test_v4_keeps_display_formula_over_nested_text():
    image = np.broadcast_to(np.uint8(0), (1600, 1600, 3))
    rows = np.array([
        [14, .99, 0, 0, 1600, 0, 1600, 1600, 0, 1600],
        [5, .92, 10, 10, 100, 10, 100, 80, 10, 80],
        [22, .85, 20, 20, 40, 20, 40, 40, 20, 40],
        [22, .79, 21, 21, 41, 21, 41, 41, 21, 41],
    ], dtype=np.float32)
    relative = np.zeros((1, 4, 4), dtype=np.float32)
    outputs = (rows, np.array([4]), np.arange(4)[None], relative, relative, np.zeros((1, 5)))

    page, = decode_v4(outputs, [image], V4_LABELS, .3, "auto")
    assert page.boxes == [[10, 10, 100, 80]]


@pytest.mark.parametrize("bottom", [690, 830])
def test_rapid_v4_defers_to_two_columns_only_when_both_cover_the_parent(bottom):
    image = np.zeros((1000, 800, 3), dtype=np.uint8)
    boxes = [[50, 120, 750, 850], [57, 128, 381, 842],
             [402, 129, 744, 460], [421, 491, 734, bottom]]
    cls = V4_LABELS.index("content")
    rows = np.array([
        [cls, .9, x0, y0, x1, y0, x1, y1, x0, y1]
        for x0, y0, x1, y1 in boxes
    ], dtype=np.float32)
    relative = np.zeros((1, 4, 4), dtype=np.float32)
    outputs = (rows, np.array([4]), np.arange(4)[None], relative, relative, np.zeros((1, 5)))

    page, = decode_v4(outputs, [image], V4_LABELS, .3, "rect")
    assert {tuple(box) for box in page.boxes} == set(map(tuple, boxes[1:] if bottom == 830 else boxes))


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
