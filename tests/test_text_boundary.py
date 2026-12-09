import pytest

from rapid_doc.backend.pipeline.para_split import para_split
from rapid_doc.utils.text_boundary import merge_text_line_contents, uses_unspaced_script
from rapid_doc.backend.pipeline.pipeline_middle_json_mkcontent import merge_para_with_text


@pytest.mark.parametrize(("text", "expected"), [
    ("中文段落", True), ("かなの文章", True), ("한국어 문장", False),
    ("English words", False), ("中文 text with more Latin letters", False),
    ("123 ，。", False), ("", False),
])
def test_script_threshold(text, expected):
    assert uses_unspaced_script(text) is expected


@pytest.mark.parametrize(("lines", "expected"), [
    (["中文", "段落"], "中文段落"),
    (["中文 English", "words"], "中文 English words"),
    (["한국어", "문장"], "한국어 문장"),
    (["inter-", "national"], "international"),
    (["self-", "contained"], "self-contained"),
    (["https://example.org/a", "/b", "?q=c"], "https://example.org/a/b?q=c"),
    (["https://a.test", "https://b.test"], "https://a.test https://b.test"),
    (["123–", "456"], "123–456"),
])
def test_pdf_text_joins_actual_line_boundaries(lines, expected):
    block = {"type": "text", "lines": [
        {"spans": [{"type": "text", "content": line}]} for line in lines
    ]}
    assert merge_para_with_text(block) == expected
    assert [line["spans"][0]["content"] for line in block["lines"]] == lines


def test_font_span_boundary_does_not_split_a_word_or_remove_a_hard_hyphen():
    block = {"type": "text", "lines": [{"spans": [
        {"type": "text", "content": "foo-", "bbox": [0, 0, 20, 10]},
        {"type": "text", "content": "bar", "bbox": [20, 0, 30, 10]},
        {"type": "text", "content": "next", "bbox": [34, 0, 50, 10]},
    ]}]}
    assert merge_para_with_text(block) == "foo-bar next"


def test_formula_is_not_rewritten_as_an_english_word():
    block = {"type": "text", "lines": [
        {"spans": [{"type": "inline_equation", "content": "x-y-"}]},
        {"spans": [{"type": "text", "content": "next"}]},
    ]}
    assert merge_para_with_text(block) == "$x-y-$ next"


@pytest.mark.parametrize("formula_rows", [False, True])
def test_centered_numeric_annotation_keeps_derivation_rows(formula_rows):
    def row(box, kind, content):
        return {"bbox": box, "spans": [{"type": kind, "content": content}]}

    kind = "inline_equation" if formula_rows else "text"
    lines = [
        row([190, 0, 210, 10], "text", "53"),
        row([0, 23, 390, 33], "text", "下面开始推导"),
        row([0, 40, 260, 50], kind, "x=1" if formula_rows else "第一段正文"),
        row([0, 56, 260, 66], kind, "y=2" if formula_rows else "第二段正文"),
        row([0, 72, 240, 82], kind, "x+y=3" if formula_rows else "正文继续"),
    ]
    page = {"page_idx": 0, "page_size": [420, 200], "preproc_blocks": [
        {"bbox": [0, 0, 390, 82], "type": "text", "lines": lines},
    ]}
    para_split([page])
    markdown = merge_para_with_text(page["para_blocks"][0])
    if formula_rows:
        assert markdown.splitlines() == ["53  ", "下面开始推导  ", "$x=1$  ", "$y=2$  ", "$x+y=3$"]
    else:
        assert "\n" not in markdown


@pytest.mark.parametrize(("latex", "expected"), [
    ("$t ( 2 1 4 3 ) = 1$  所", "$t ( 2 1 4 3 ) = 1$  所"),
    (r" 则  $\left| A^{*} \right| =$", r"则  $\left| A^{*} \right| =$"),
    (r"$\text{\$4.48}$", r"$\text{\$4.48}$"),
    (r"\text{\$4.48}", r"$\text{\$4.48}$"),
    (r"\text{if $x$ is positive}", r"$\text{if $x$ is positive}$"),
    ("$a=1$ $b=2$，则", "$a=1$ $b=2$，则"),
    ("取 $a=1$$b=2$", "取 $a=1$ $b=2$"),
    (r"$\text{\$4.48}$ and $y$", r"$\text{\$4.48}$ and $y$"),
])
def test_pdf_formula_export_does_not_double_wrap_mixed_inline_output(latex, expected):
    block = {"type": "text", "lines": [{"spans": [
        {"type": "inline_equation", "content": latex},
        {"type": "inline_equation", "content": "y^2"},
    ]}]}
    assert merge_para_with_text(block) == f"{expected} $y^2$"


def test_surrogates_are_removed_in_the_shared_line_rules():
    assert merge_text_line_contents(["a\ud800", "b"]) == "a b"
    assert merge_para_with_text({"type": "text", "lines": [
        {"spans": [{"type": "text", "content": "a\ud800b"}]},
    ]}) == "ab"
def test_ocr_merge_keeps_adjacent_rows_with_a_bridging_box():
    from rapid_doc.utils.ocr_utils import bbox_to_points, merge_det_boxes, points_to_bbox

    upper = (10, 10, 210, 30)
    lower = (10, 31, 210, 51)
    bridge = (200, 14, 240, 47)
    boxes = [bbox_to_points(box) for box in (upper, lower, bridge)]
    assert {tuple(points_to_bbox(box)) for box in merge_det_boxes(boxes)} == {upper, lower, bridge}

    same_row = [bbox_to_points(box) for box in (upper, (205, 11, 255, 31))]
    assert [tuple(points_to_bbox(box)) for box in merge_det_boxes(same_row)] == [(10, 10, 255, 31)]
