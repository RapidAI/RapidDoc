import pytest

from rapid_doc.backend.pipeline.analyze_utils import _native_row_gaps, _without_native_rows
from rapid_doc.backend.pipeline.layout_recovery import _conflicts_with_recognized, _native_lines
from rapid_doc.backend.pipeline.layout_recovery import (
    _attach_recovered_row_fragments, _between_layout_blocks, _has_foreground_ink,
    _prose_media, _poly, recover_unread_body_lines,
)
from rapid_doc.backend.utils.utils import filter_overlap_boxes
from rapid_doc.utils.span_block_fix import fill_spans_in_blocks
import numpy as np


@pytest.mark.parametrize("reverse", [False, True])
def test_v4_keeps_distinct_display_formula_at_text_edge(reverse):
    def region(label, score, x0, y0, x1, y1):
        return {"original_label": label, "score": score,
                "poly": [x0, y0, x1, y0, x1, y1, x0, y1]}

    text = region("text", .32, 0, 0, 300, 160)
    edge_formula = region("display_formula", .53, 5, 80, 295, 159)
    middle_formula = region("display_formula", .53, 5, 40, 295, 119)
    top_formula = region("display_formula", .53, 5, 1, 295, 80)
    low_confidence = {**edge_formula, "score": .30}
    rows = [edge_formula, text] if reverse else [text, edge_formula]
    assert filter_overlap_boxes(rows, False) == [text]
    retained_formula = {**edge_formula, "separate_display_formula": True}
    assert filter_overlap_boxes(rows, False, preserve_edge_display_formula=True) == (
        [retained_formula, text] if reverse else [text, retained_formula]
    )
    for formula in (middle_formula, top_formula, low_confidence):
        assert filter_overlap_boxes(
            [text, formula], False, preserve_edge_display_formula=True
        ) == [text]

    inset_formula = region("display_formula", .53, 90, 83, 295, 159)
    containing_row = region("text", .33, 2, 82, 299, 160)
    rows = [inset_formula, text, containing_row] if reverse else [text, containing_row, inset_formula]
    assert filter_overlap_boxes(rows, False, preserve_edge_display_formula=True) == [text]


def test_retained_display_formula_is_not_claimed_by_overlapping_paragraph():
    text_block = [0, 0, 300, 160, None, None, None, "text", None, None, "text", 0]
    formula_block = [5, 80, 295, 159, None, None, None, "interline_equation", None, None,
                     "display_formula", 1]
    text = {"type": "text", "bbox": [5, 5, 290, 25], "content": "Proof"}
    formula = {"type": "interline_equation", "bbox": formula_block[:4], "content": "a=b",
               "original_order": 1, "separate_display_formula": True}
    filled, remaining = fill_spans_in_blocks([text_block, formula_block], [text, formula], .5)
    assert [block["spans"] for block in filled] == [[text], [formula]]


@pytest.mark.parametrize("owner_order,owner_windows,has_formula,goes_to_owner", [
    (2.5, [[45, 0, 150, 80]], False, True),
    (2.5, [[45, 0, 150, 80]], True, False),
    (None, [[45, 0, 150, 80]], False, False),
    (2.5, [[90, 0, 150, 80]], False, False),
    (2.5, [[45, 0, 150, 80], [50, 0, 150, 80]], False, False),
])
def test_overlapping_text_blocks_prefer_a_unique_ocr_owner(
    owner_order, owner_windows, has_formula, goes_to_owner,
):
    def block(box, kind, order):
        return [*box, None, None, None, kind, None, None, kind, order]

    blocks = [block([0, 0, 100, 80], "text", 1)]
    blocks.extend(block(box, "title", 2.5) for box in owner_windows)
    line = {"type": "text", "bbox": [60, 10, 85, 20], "content": "Label",
            "original_order": owner_order}
    formula = {**line, "type": "inline_equation", "content": "a=b"}
    spans = [line, formula] if has_formula else [line]
    filled, remaining = fill_spans_in_blocks(blocks, spans.copy(), .5)
    assert filled[0]["spans"] == ([] if goes_to_owner else spans)
    assert filled[1]["spans"] == ([line] if goes_to_owner else [])
    assert not remaining


def test_ocr_owner_preference_keeps_existing_caption_assignment_order():
    blocks = [
        [0, 0, 100, 80, None, None, None, "text", None, None, "text", 1],
        [40, 0, 100, 80, None, None, None, "table_caption", None, None, "table_caption", 2],
        [45, 0, 150, 80, None, None, None, "text", None, None, "text", 3],
    ]
    span = {"type": "text", "bbox": [60, 10, 85, 20], "content": "Label", "original_order": 3}
    filled, remaining = fill_spans_in_blocks(blocks, [span], .5)
    assert [block["spans"] for block in filled] == [[span], [], []]
    assert not remaining
    assert remaining == []


def test_partial_native_block_only_recognizes_missing_rows():
    def quad(left, top, right, bottom):
        return [[left, top], [right, top], [right, bottom], [left, bottom]]

    image = np.full((60, 120, 3), 255, dtype=np.uint8)
    crop = (5, 5, 0, 0, 110, 50, 120, 60)
    native = [quad(40, 35, 55, 45), quad(65, 35, 70, 45)]
    assert _native_row_gaps(image, native, crop) == []

    image[14:23, 20:90] = 0
    bands = _native_row_gaps(image, native, crop)
    missing = quad(20, 14, 90, 23)
    same_row = quad(56, 34, 64, 44)
    assert bands
    assert _without_native_rows([missing, same_row], bands) == [missing]


def test_native_recovery_geometry_ignores_trailing_line_breaks():
    line = {"bbox": (10, 5, 120, 15), "spans": [{"chars": [
        {"char": "A", "bbox": (10, 5, 18, 15)},
        {"char": "\r", "bbox": (120, 10, 120, 10)},
        {"char": "\n", "bbox": (120, 10, 120, 10)},
    ]}]}
    page = {"blocks": [{"lines": [line]}]}
    assert list(_native_lines(page, 2)) == [((20, 10, 36, 30), "A\r\n")]


def test_single_caption_between_title_and_image_has_body_owner():
    assert _between_layout_blocks((0, 20, 100, 30), [(0, 5, 100, 18)], [(0, 32, 100, 100)])
    assert not _between_layout_blocks((0, 20, 100, 30), [], [(0, 0, 100, 18), (0, 32, 100, 100)])
    assert not _between_layout_blocks((0, 20, 100, 30), [(150, 5, 250, 18)], [(0, 32, 100, 100)])


def test_pale_bleed_through_is_not_foreground_but_gray_text_is():
    image = np.full((20, 100, 3), 250, dtype=np.uint8)
    image[5:15, 10:40] = 225
    assert not _has_foreground_ink(image, (0, 0, 100, 20))
    image[5:15, 10:40] = 170
    assert _has_foreground_ink(image, (0, 0, 100, 20))
    image[:] = 60
    image[5:15, 10:40] = 240
    assert _has_foreground_ink(image, (0, 0, 100, 20))
from rapid_doc.utils.enum_class import CategoryId, ContentType
from rapid_doc.utils.span_pre_proc import (
    remove_overlaps_low_confidence_spans,
    remove_overlaps_min_spans,
)


def test_scanned_prose_only_releases_weak_unstructured_media():
    media = {'category_id': CategoryId.ImageBody, 'original_label': 'image', 'score': 0.4,
             'poly': [0, 0, 440, 0, 440, 900, 0, 900]}
    lines = [((30, y, 330, y + 10), None) for y in range(50, 650, 30)]
    assert _prose_media([media], lines, 1000, 1000) == {id(media)}
    assert not _prose_media([media], lines[:5], 1000, 1000)
    assert not _prose_media([dict(media, score=0.8)], lines, 1000, 1000)
    assert not _prose_media([dict(media, original_label='chart')], lines, 1000, 1000)
    body = dict(media, category_id=CategoryId.Text, original_label='text')
    assert not _prose_media([media, body], lines, 1000, 1000)
    table = dict(media, category_id=CategoryId.TableBody, original_label='table')
    table['html'] = '<table>' + '<tr><td>A</td><td>Value</td></tr>' * 8 + '</table>'
    assert _prose_media([table], lines, 1000, 1000) == {id(table)}
    table['html'] = '<table>' + '<tr><td>Item</td><td>Value</td></tr>' * 8 + '</table>'
    assert not _prose_media([table], lines, 1000, 1000)
    long_text = 'Detailed description ' * 10
    row = f'<tr><td>{long_text}</td><td>Reference</td><td>Test result</td><td> </td></tr>'
    table['html'] = '<table>' + row * 3 + '</table>'
    assert not _prose_media([table], lines, 1000, 1000)
    row = f'<tr><td>{long_text}</td><td>A</td><td>B</td><td> </td></tr>'
    table['html'] = '<table>' + row * 3 + '</table>'
    assert _prose_media([table], lines, 1000, 1000) == {id(table)}


def test_recovered_row_only_takes_reliable_fragment_inside_unique_body():
    def item(category, box, **fields):
        return dict(category_id=category, poly=_poly(box), original_order=3, **fields)

    body = item(CategoryId.Text, (10, 0, 100, 90))
    anchor = item(CategoryId.OcrText, (10, 70, 20, 80),
                  text='Label', layout_recovered_text=True)
    fragment = item(CategoryId.OcrText, (30, 70, 100, 80),
                    text='Value', unassigned_text=True, score=.98)
    lower = item(CategoryId.OcrText, (30, 81, 100, 90),
                 text='Other row', unassigned_text=True, score=.99)
    layout = [body, anchor, fragment, lower]
    before = [dict(entry) for entry in layout]
    ids = {id(entry) for entry in layout}
    _attach_recovered_row_fragments(layout, ids - {id(body)})
    assert layout == before
    _attach_recovered_row_fragments(layout, ids)
    assert not fragment.get('unassigned_text')
    assert fragment['original_order'] == anchor['original_order']
    assert lower == before[-1]


def test_scanned_prose_keeps_media_when_recognition_does_not_confirm_it():
    media = {'category_id': CategoryId.ImageBody, 'poly': [0, 0, 400, 0, 400, 900, 0, 900]}
    recovered = {'category_id': CategoryId.Text, 'poly': [20, 20, 300, 20, 300, 500, 20, 500]}
    page = {'layout_res': [recovered], 'ocr_res_list': []}
    recover_unread_body_lines([(page, [], [(0, media)], {id(recovered)})], None, {})
    assert page['layout_res'] == [media]


def test_scanned_recovery_builds_paragraphs_from_recognized_lines_only():
    def candidate(box, text, category=CategoryId.OcrText):
        return {"category_id": category, "poly": _poly(box), "text": text,
                "score": .95, "pending_layout_recovery": True}

    page = {"layout_res": [
        candidate((20, 0, 200, 14), "", CategoryId.LowScoreText),
        candidate((20, 30, 110, 44), "First line"),
        candidate((20, 51, 105, 65), "Second line"),
        candidate((20, 70, 180, 84), "", CategoryId.LowScoreText),
    ], "ocr_res_list": []}
    recover_unread_body_lines([(page, [], [], set())], None, {})
    body, *spans = page["layout_res"]
    assert body["category_id"] == CategoryId.Text
    assert body["poly"] == _poly((20, 30, 110, 65))
    assert [span["text"] for span in spans] == ["First line", "Second line"]
    assert all(span.get("layout_recovered_text") for span in spans)


@pytest.mark.parametrize("category,field", [
    (CategoryId.OcrText, "text"),
    (CategoryId.InterlineEquation_YOLO, "latex"),
])
def test_full_page_line_cannot_replace_smaller_recognized_content(category, field):
    item = {"category_id": category, "poly": [50, 0, 90, 0, 90, 10, 50, 10], field: "w^2+3w+4"}
    assert _conflicts_with_recognized((0, 0, 100, 10), [item])
    assert not _conflicts_with_recognized((0, 11, 100, 21), [item])
    item[field] = ""
    assert not _conflicts_with_recognized((0, 0, 100, 10), [item])


@pytest.mark.parametrize("remove", [
    remove_overlaps_low_confidence_spans, remove_overlaps_min_spans,
])
@pytest.mark.parametrize("kind", [
    ContentType.TEXT, ContentType.INLINE_EQUATION, ContentType.INTERLINE_EQUATION,
])
@pytest.mark.parametrize("reverse", [False, True])
def test_recognized_content_wins_over_larger_high_confidence_recovery(remove, kind, reverse):
    existing = {"type": kind, "bbox": [50, 0, 90, 10], "content": "w^2", "score": 0.7}
    recovered = {
        "type": ContentType.TEXT, "bbox": [0, 0, 100, 10],
        "content": "49.w2", "score": 0.99, "layout_recovered_text": True,
    }
    spans = [existing, recovered]
    if reverse:
        spans.reverse()
    kept, dropped = remove(spans)
    assert kept == [existing]
    assert dropped == [recovered]


@pytest.mark.parametrize("image_size, owner_order, keeps_text", [
    (90, 2, True),
    (90, 3, False),
    (40, 2, False),
])
def test_large_image_does_not_erase_text_from_its_own_layout_block(
    image_size, owner_order, keeps_text,
):
    image = {"type": ContentType.IMAGE, "bbox": [0, 0, image_size, image_size]}
    text = {
        "type": ContentType.TEXT, "bbox": [10, 10, 30, 15],
        "content": "Body text", "original_order": 2,
    }
    owner = [5, 5, 35, 25, None, None, None, "text", None, None, "text", owner_order]
    kept, _ = remove_overlaps_min_spans([image, text], blocks=[owner], page_area=10000)
    assert kept == ([image, text] if keeps_text else [image])
