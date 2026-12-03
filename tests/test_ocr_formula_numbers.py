from copy import deepcopy

import pytest

from rapid_doc.backend.pipeline.model_json_to_middle_json import _recover_ocr_formula_numbers


def _block(kind, box, content, index):
    return {
        "type": kind, "bbox": box, "index": index,
        "lines": [{"spans": [{"type": kind, "content": content, "bbox": box}]}],
    }


def _page():
    return {"page_size": [1080, 1527], "preproc_blocks": [
        _block("interline_equation", [362, 352, 713, 430], r"\mu_0 mg=6\tag{11}", 0),
        _block("text", [50, 688, 166, 749], "可见", 1),
        _block("interline_equation", [278, 852, 802, 936], r"kx'-mg<\mu_0Mg", 2),
        _block("text", [82, 1019, 190, 1082], "（１２）", 3),
        _block("text", [49, 1192, 970, 1258], "所以 A 只能停在这里，系统静止。", 4),
    ]}


def _span(page, index):
    return page["preproc_blocks"][index]["lines"][0]["spans"][0]


def test_recovers_detached_next_formula_number_without_reordering_prose():
    page = _page()
    _recover_ocr_formula_numbers(page)
    assert [block["index"] for block in page["preproc_blocks"]] == [0, 1, 2, 4]
    assert _span(page, 2)["content"] == r"kx'-mg<\mu_0Mg\tag{12}"
    assert _span(page, 0)["content"].endswith(r"\tag{11}")


@pytest.mark.parametrize("case", ["without_anchor", "prose_item", "out_of_sequence", "other_column",
                                   "too_far", "already_tagged", "mixed_spans"])
def test_does_not_reassign_ambiguous_ocr_numbers(case):
    page = _page()
    blocks = page["preproc_blocks"]
    if case == "without_anchor":
        _span(page, 0)["content"] = r"\mu_0 mg=6"
    elif case == "prose_item":
        _span(page, 3)["content"] = "(12) This is a list item"
    elif case == "out_of_sequence":
        _span(page, 3)["content"] = "(22)"
    elif case == "other_column":
        blocks[0]["bbox"] = [80, 352, 420, 430]
        blocks[2]["bbox"] = [80, 852, 420, 936]
        blocks[3]["bbox"] = [610, 1019, 720, 1082]
        blocks[4]["bbox"] = [570, 1192, 1040, 1258]
    elif case == "too_far":
        blocks[3]["bbox"] = [82, 1100, 190, 1163]
    elif case == "already_tagged":
        _span(page, 2)["content"] += r"\tag{10}"
    else:
        blocks[3]["lines"][0]["spans"].append({"type": "inline_equation", "content": "x"})
    expected = deepcopy(page)
    _recover_ocr_formula_numbers(page)
    assert page == expected
