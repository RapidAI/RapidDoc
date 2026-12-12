from rapid_doc.backend.pipeline.pipeline_magic_model import MagicModel
from rapid_doc.utils.block_pre_proc import prepare_block_bboxes, process_groups
from rapid_doc.utils.span_block_fix import fill_spans_in_blocks, fix_block_spans
from rapid_doc.utils.magic_model_utils import _column_owner
from rapid_doc.utils.span_pre_proc import chars_to_content


def test_native_code_indentation_from_collapsed_spaces():
    for label, x, expected in [
        ("algorithm", 34, "    x"),
        ("algorithm", 58, "        x"),
        ("algorithm", 36, " x"),
        ("algorithm", 500, " x"),
        ("text", 34, "x"),
    ]:
        span = {"original_label": label, "chars": [
            {"char": " ", "char_idx": 0, "bbox": [10, 0, 16, 10]},
            {"char": "x", "char_idx": 1, "bbox": [x, 0, x + 6, 10]},
        ]}
        chars_to_content(span)
        assert span["content"] == expected


def test_ambiguous_or_vertical_caption_keeps_distance_matching():
    bodies = [{"bbox": [0, 0, 100, 90]}, {"bbox": [0, 120, 100, 210]}]
    assert _column_owner(bodies, [0, 98, 100, 112]) is None
    assert _column_owner(bodies, [0, 92, 5, 103]) is None


def det(category, x0, y0, x1, y1):
    return dict(category_id=category, score=1, poly=[x0, y0, x1, y0, x1, y1, x0, y1])


def test_image_note_keeps_role_and_group():
    model = MagicModel({"layout_dets": [det(3, 10, 20, 110, 90), det(4, 10, 5, 110, 15),
                                       det(7, 10, 95, 110, 105)]}, 1)
    body, caps, notes, _ = process_groups(model.get_imgs(), "image_body", "image_caption_list", "image_footnote_list")
    boxes, _, _ = prepare_block_bboxes(body, caps, notes, [], [], [], [], [], [], [], 200, 200)
    spans = [{"type": "text", "bbox": [12, 96, 85, 104], "content": "Source: 2026"}]
    blocks, _ = fill_spans_in_blocks(boxes, spans, 0.5)
    fixed = fix_block_spans(blocks)
    note = next(b for b in fixed if b["type"] == "image_footnote")
    assert note["group_id"] == body[0]["group_id"]
    assert note["lines"][0]["spans"][0]["content"] == "Source: 2026"


def test_orphan_annotations_become_text():
    model = MagicModel({"layout_dets": [det(k, 10, y, 110, y+10)
                                       for k, y in [(4, 10), (6, 30), (7, 50), (101, 70)]]}, 1)
    assert len(model.get_text_blocks()) == 4


def test_caption_prefers_its_column_over_closer_side_edge():
    for kind in (3, 5):
        model = MagicModel({"layout_dets": [det(kind, 0, 0, 100, 140), det(kind, 104, 0, 204, 90),
                                           det(kind+1, 104, 100, 204, 112)]}, 1)
        groups = model.get_imgs() if kind == 3 else model.get_tables()
        prefix = "image" if kind == 3 else "table"
        owners = [g[prefix+"_body"]["bbox"][0] for g in groups if g[prefix+"_caption_list"]]
        assert owners == [104]


def test_pp_media_labels_require_aligned_body():
    for kind in (3, 5):
        items = [
            det(kind, 160, 970, 778, 1307),
            dict(det(1, 153, 864, 389, 897), original_label="figure_title"),
            dict(det(1, 162, 1320, 430, 1350), original_label="vision_footnote"),
            dict(det(1, 800, 865, 990, 895), original_label="figure_title"),
        ]
        model = MagicModel({"layout_dets": items}, 1)
        groups = model.get_imgs() if kind == 3 else model.get_tables()
        prefix = "image" if kind == 3 else "table"
        assert len(groups[0][prefix + "_caption_list"]) == 1
        assert len(groups[0][prefix + "_footnote_list"]) == 1
        assert len(model.get_text_blocks()) == 1


def test_v4_keeps_unassigned_annotations_in_text_stream():
    page = {
        "page_info": {"_layout_preserve_v4_regions": True},
        "layout_dets": [
            det(3, 160, 970, 778, 1307),
            dict(det(1, 153, 864, 389, 897), original_label="figure_title"),
            dict(det(1, 162, 1320, 430, 1350), original_label="vision_footnote"),
        ],
    }
    model = MagicModel(page, 1)
    group, = model.get_imgs()
    assert not group["image_caption_list"]
    assert not group["image_footnote_list"]
    assert len(model.get_text_blocks()) == 2
