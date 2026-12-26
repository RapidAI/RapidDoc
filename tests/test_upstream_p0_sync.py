"""Regression tests for Batch 1 (P0) upstream sync from MinerU 4.5.2 and DocVortex 0.9.2+."""

from __future__ import annotations

import re
from string import ascii_letters

import pytest

from rapid_doc.backend.office.office_magic_model import MagicModel as OfficeMagicModel
from rapid_doc.backend.office.office_magic_model import classify_caption_blocks
from rapid_doc.backend.pipeline.pipeline_magic_model import MagicModel as PdfMagicModel
from rapid_doc.model.formula import fix_utils
from rapid_doc.model.formula.rapid_formula_self.model_handler.pp_formulanet_plus.post_process import (
    UniMERNetDecode,
)
from rapid_doc.utils.enum_class import BlockType, ContentType
from rapid_doc.utils.span_pre_proc import calculate_char_in_span, calculate_text_in_span
from rapid_doc.utils.table_merge import merge_table


# ---------------------------------------------------------------------------
# P0-1: Native PDF span edge single quotes and backticks (MinerU 6480a21ba)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ch", ["'", "’", "`"])
def test_native_span_edge_keeps_trailing_quotes_and_backtick(ch: str) -> None:
    span_bbox = [10.0, 10.0, 100.0, 22.0]
    # Character starts inside right edge of span, center is slightly outside right edge.
    char_bbox = [98.0, 11.0, 104.0, 21.0]
    assert calculate_char_in_span(char_bbox, span_bbox, ch) is True
    assert calculate_text_in_span(char_bbox, span_bbox, ch) is True


def test_native_span_edge_keeps_leading_left_single_quote() -> None:
    span_bbox = [10.0, 10.0, 100.0, 22.0]
    # Character ends inside left edge of span, center is slightly outside left edge.
    char_bbox = [6.0, 11.0, 12.0, 21.0]
    assert calculate_char_in_span(char_bbox, span_bbox, "‘") is True
    assert calculate_text_in_span(char_bbox, span_bbox, "‘") is True


# ---------------------------------------------------------------------------
# P0-2: Overlapping seals do not break table continuation or caption ownership
# ---------------------------------------------------------------------------

def _table_para_block(html: str, bbox: list[float], caption_text: str | None = None) -> dict:
    blocks = []
    if caption_text is not None:
        blocks.append({
            "type": BlockType.TABLE_CAPTION,
            "bbox": [bbox[0], bbox[1] - 15.0, bbox[2], bbox[1] - 2.0],
            "lines": [{"spans": [{"type": ContentType.TEXT, "content": caption_text}]}],
        })
    blocks.append({
        "type": BlockType.TABLE_BODY,
        "bbox": bbox,
        "lines": [{"spans": [{"type": ContentType.TABLE, "html": html}]}],
    })
    return {"type": BlockType.TABLE, "bbox": bbox, "blocks": blocks}


def _seal_para_block(bbox: list[float]) -> dict:
    return {
        "type": BlockType.IMAGE,
        "bbox": bbox,
        "blocks": [
            {
                "type": BlockType.IMAGE_BODY,
                "bbox": bbox,
                "lines": [
                    {
                        "spans": [
                            {
                                "type": ContentType.IMAGE,
                                "original_label": "seal",
                                "content": "公章",
                            }
                        ]
                    }
                ],
            }
        ],
    }


def test_merge_table_allows_overlapping_seals_at_page_boundaries() -> None:
    t1 = _table_para_block(
        "<table><tr><td>A</td><td>B</td></tr><tr><td>1</td><td>2</td></tr></table>",
        [50.0, 500.0, 400.0, 700.0],
    )
    seal_overlap_p1 = _seal_para_block([320.0, 620.0, 420.0, 720.0])
    t2 = _table_para_block(
        "<table><tr><td>3</td><td>4</td></tr></table>",
        [50.0, 60.0, 400.0, 200.0],
    )
    seal_overlap_p2 = _seal_para_block([60.0, 50.0, 140.0, 120.0])

    pages = [
        {"para_blocks": [t1, seal_overlap_p1]},
        {"para_blocks": [seal_overlap_p2, t2]},
    ]
    merge_table(pages)

    merged_html = t1["blocks"][0]["lines"][0]["spans"][0]["html"]
    assert "<td>3</td>" in merged_html
    assert "<td>4</td>" in merged_html
    assert t2["blocks"][0].get("lines_deleted") is True
    # Seals remain in their original reading order.
    assert pages[0]["para_blocks"][1] is seal_overlap_p1
    assert pages[1]["para_blocks"][0] is seal_overlap_p2


def test_merge_table_blocks_when_intervening_seal_does_not_overlap_table() -> None:
    t1 = _table_para_block(
        "<table><tr><td>A</td><td>B</td></tr><tr><td>1</td><td>2</td></tr></table>",
        [50.0, 500.0, 400.0, 650.0],
    )
    # Touching edge (y0 == 650) or completely separate does not count as overlapping.
    seal_touching = _seal_para_block([320.0, 650.0, 420.0, 720.0])
    t2 = _table_para_block(
        "<table><tr><td>3</td><td>4</td></tr></table>",
        [50.0, 60.0, 400.0, 200.0],
    )
    pages = [
        {"para_blocks": [t1, seal_touching]},
        {"para_blocks": [t2]},
    ]
    merge_table(pages)

    html1 = t1["blocks"][0]["lines"][0]["spans"][0]["html"]
    assert "<td>3</td>" not in html1
    assert not t2["blocks"][0].get("lines_deleted")


def test_pdf_magic_model_overlapping_seal_does_not_steal_table_caption_or_footnote() -> None:
    def det(cat: int, x0: float, y0: float, x1: float, y1: float, **extra) -> dict:
        return {
            "category_id": cat,
            "score": 0.99,
            "poly": [x0, y0, x1, y0, x1, y1, x0, y1],
            **extra,
        }

    page = {
        "layout_dets": [
            det(1, 100, 80, 400, 96, original_label="figure_title"),
            det(5, 100, 100, 400, 260, original_label="table"),
            det(3, 300, 200, 410, 280, original_label="seal"),
            det(1, 100, 266, 400, 282, original_label="vision_footnote"),
        ]
    }
    model = PdfMagicModel(page, 1.0)
    tables = model.get_tables()
    imgs = model.get_imgs()

    assert len(tables) == 1
    assert len(tables[0]["table_caption_list"]) == 1
    assert len(tables[0]["table_footnote_list"]) == 1
    assert len(imgs) == 1
    assert imgs[0]["image_body"]["original_label"] == "seal"
    assert imgs[0]["image_caption_list"] == []
    assert imgs[0]["image_footnote_list"] == []


# ---------------------------------------------------------------------------
# P0-3: Formula LaTeX repair & idempotent post-processing (MinerU 4.5.2)
# ---------------------------------------------------------------------------

def _post_process(text: str) -> str:
    decoder = object.__new__(UniMERNetDecode)
    return decoder.post_process(text)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"\mathring \mathrm { A }", r"\mathring{\mathrm { A }}"),
        (r"\Dot{x}+\Bar{y}", r"\dot{x}+\bar{y}"),
        (r"{x", r"{x}"),
        (r"\upalpha + \emph{x}", r"\alpha + {x}"),
        (r"\textcircled{a} + \textcircled{c}", r"\textcircled{a} + \textcircled{c}"),
        (r"\circled{1} + \textcircled{c}", r"\textcircled{1} + \textcircled{c}"),
        (r"\mathrm { ^ { \mathrm { { \textell } } } N F }", r"\mathrm { ^ { \mathrm { { \ell } } } N F }"),
        (r"{ \theequation \mathit { 1 , 5 2 } }\tag{16}", r"{ {} \mathit { 1 , 5 2 } }\tag{16}"),
        (r"\textellipsis + \textellX + \theequationX", r"… + \textellX + \theequationX"),
        (r"\\textell + \\theequation", r"\\textell + \\theequation"),
        (r"\dag + \ddag + \Tilde{p} + \hdots + \pounds", r"\dagger + \ddagger + \tilde{p} + \cdots + £"),
        (r"\textbf{\textsc{test}} + \textsc{p}_{i}", r"\textbf{{test}} + {p}_{i}"),
        (r"\\\textsc { \tiny { F C } } \dag", r"\\ { \tiny { F C } } \dagger"),
        (
            r"\begin{array}{l} f = \begin{cases} 1 & x \\ 0",
            r"\begin{array}{l} f = \begin{cases} 1 & x \\ 0 \end{cases} \end{array}",
        ),
        (
            r"\begin{array}{c} \begin{pmatrix} a \end{pmatrix} \begin{aligned} b &= c",
            r"\begin{array}{c} \begin{pmatrix} a \end{pmatrix} \begin{aligned} b &= c \end{aligned} \end{array}",
        ),
        (
            r"x & y \end{cases} \end{array}",
            r"\begin{array}{c} \begin{cases} x & y \end{cases} \end{array}",
        ),
        (r"\begin{align*} a &= b", r"\begin{align*} a &= b \end{align*}"),
        (
            r"\begin{aligned}x&=\begin{cases}a\\b\end{cases}\end{cases}.",
            r"\begin{aligned}x&=\begin{cases}a\\b\end{cases}\end{aligned}.",
        ),
        (
            r"\begin{aligned} { h \left( | a _ { n } \rangle } & { { } \Big | | s _ { N } \rangle \right) \leq } \\ { h } & { { } \left( x \right) . } \\ \end{aligned}",
            r"\begin{aligned} { h ( | a _ { n } \rangle } & { { } \Big | | s _ { N } \rangle ) \leq } \\ { h } & { { } \left( x \right) . } \\ \end{aligned}",
        ),
        (r"\begin{cases}[1;1]\\[1;0]\\[0;1]\end{cases}", r"\begin{cases}[1;1]\\{}[1;0]\\{}[0;1]\end{cases}"),
        (r"x_{i}_{j}+y^{n}^{2}", r"x_{i}{}_{j}+y^{n}{}^{2}"),
        (r"\uppartial\upmathfrak{u}+\upint_0^1 f(x)\,dx", r"\partial\mathfrak{u}+⨛_0^1 f(x)\,dx"),
        (r"X \upmodels Y", "X ⫫ Y"),
        (r"a\\\upalpha\\\upk\\\Updelta", r"a\\\alpha\\\mathrm{k}\\\Delta"),
        (r"\textquotedblleft x\textquotedblright", "“ x”"),
        (r"\text{\textquotedblleft yes\textquotedblright}", r"\text{“ yes”}"),
        (r"\P \slash \textmu \textlangle x \textrangle \textless \textbar", "¶ / µ ⟨ x ⟩ < |"),
        (r"\sqrt{\frac{5+\sqrt{5}}}", r"\sqrt{{5+\sqrt{5}}}"),
        (r"x+\stackrel{\alpha}", r"x+{\alpha}"),
        (r"\begin{aligned}x &= y }\\ z &= {w\end{aligned}", r"\begin{aligned}x &= y \\ z &= {w}\end{aligned}"),
        (r"h\quad &\phi(x)", r"h\quad \phi(x)"),
        (r"F\right\leftarrows G+\left\rightarrows", r"F\rightleftarrows G+\leftrightarrows"),
        (r"\left\llangle x\right\rrangle", r"\left\langle\!\langle x\right\rangle\!\rangle"),
    ],
)
def test_formula_post_process_repairs_and_is_idempotent(source: str, expected: str) -> None:
    fixed = _post_process(source)
    assert fixed == expected
    assert _post_process(fixed) == expected
    assert not re.search(r"(?<!\\)\\(?:enclose|unicode|circled)\b", fixed)


@pytest.mark.parametrize(
    "source",
    [
        r"\begin{array}{l} \begin{cases} x \end{array}",
        r"\begin{aligned} x &= \begin{split} y",
        r"\upharpoonleft+\upharpoonright+\upuparrows+\uparrow+\upsilon+\sideset{}{'}\sum",
        r"\updownarrow+\uplus+\Uparrow+\Updownarrow+\Upsilon",
        r"a\\upper\\update\\upalpha\\upk\\Updelta\\\\upmodels",
        r"\verb|\upalpha+\upmodels|",
        r"a\\[3pt]b\\[-1.25em]c\\[0,5em]d\\[\jot]e\\[x,y]f",
        r"\frac{\left(\begin{matrix}{a} & {b}\end{matrix}\right)}{2}",
    ],
)
def test_formula_preserves_valid_and_ambiguous_syntax(source: str) -> None:
    assert fix_utils.fix_pp_formulanet_latex(source) == source


def test_formula_upright_latin_letters() -> None:
    for letter in ascii_letters:
        assert fix_utils.fix_pp_formulanet_latex(rf"\up{letter}") == rf"\mathrm{{{letter}}}"


# ---------------------------------------------------------------------------
# P0-4: Consecutive table caption & footnote association (DocVortex 1c7593c)
# ---------------------------------------------------------------------------

def _office_text(text: str, block_type: str = "text") -> dict:
    return {"type": block_type, "content": [{"type": "text", "content": text}]}


def _office_table(html: str) -> dict:
    return {"type": "table", "content": html}


@pytest.mark.parametrize("figure", ["image", "chart"])
@pytest.mark.parametrize("title_type", ["text", "caption"])
def test_office_explicit_table_title_after_figure(figure, title_type):
    blocks = [
        {"type": figure, "content": "chart", "image_base64": "example"},
        _office_text("表1 销售数据", title_type),
        _office_text("单位：万元"),
        _office_table("<table><tr><td>1</td></tr></table>"),
    ]
    table, = OfficeMagicModel(blocks).get_table_blocks()
    assert [
        s["content"] for b in table["blocks"] if b["type"] == BlockType.TABLE_CAPTION
        for line in b["lines"] for s in line["spans"]
    ] == ["表1 销售数据", "单位：万元"]

    blocks[1:3] = [_office_text("图1 销售数据", "caption")]
    assert classify_caption_blocks(blocks)[1]["type"] == f"{figure}_caption"


def test_office_consecutive_tables_promote_title_unit_and_attach_to_following_table() -> None:
    blocks = [
        _office_text("表1 收入情况"),
        _office_text("单位：万元"),
        _office_table("<table><tr><td>1</td></tr></table>"),
        _office_text("表2 支出情况"),
        _office_text("单位：万元"),
        _office_table("<table><tr><td>2</td></tr></table>"),
    ]
    model = OfficeMagicModel(blocks)
    tables = model.get_table_blocks()
    assert len(tables) == 2

    t1_caps = [
        "".join(s["content"] for line in b["lines"] for s in line["spans"])
        for b in tables[0]["blocks"]
        if b["type"] == BlockType.TABLE_CAPTION
    ]
    t2_caps = [
        "".join(s["content"] for line in b["lines"] for s in line["spans"])
        for b in tables[1]["blocks"]
        if b["type"] == BlockType.TABLE_CAPTION
    ]
    assert t1_caps == ["表1 收入情况", "单位：万元"]
    assert t2_caps == ["表2 支出情况", "单位：万元"]


def test_office_consecutive_tables_infer_caption_below_when_chain_is_below() -> None:
    blocks = [
        _office_table("<table><tr><td>1</td></tr></table>"),
        _office_text("Table 1 Revenue"),
        _office_table("<table><tr><td>2</td></tr></table>"),
        _office_text("Table 2 Cost"),
    ]
    model = OfficeMagicModel(blocks)
    tables = model.get_table_blocks()
    assert len(tables) == 2

    t1_caps = [
        "".join(s["content"] for line in b["lines"] for s in line["spans"])
        for b in tables[0]["blocks"]
        if b["type"] == BlockType.TABLE_CAPTION
    ]
    t2_caps = [
        "".join(s["content"] for line in b["lines"] for s in line["spans"])
        for b in tables[1]["blocks"]
        if b["type"] == BlockType.TABLE_CAPTION
    ]
    assert t1_caps == ["Table 1 Revenue"]
    assert t2_caps == ["Table 2 Cost"]


def test_office_does_not_promote_prose_table_reference_as_caption() -> None:
    blocks = [
        _office_table("<table><tr><td>1</td></tr></table>"),
        _office_text("表明公司盈利能力持续增强。"),
        _office_text("Table 1 shows the breakdown of expenses."),
    ]
    classified = classify_caption_blocks(blocks)
    assert classified[1]["type"] == "text"
    assert classified[2]["type"] == "text"


def test_pdf_stacked_table_caption_cluster_stays_with_following_table() -> None:
    def det(cat: int, x0: float, y0: float, x1: float, y1: float) -> dict:
        return {
            "category_id": cat,
            "score": 0.99,
            "poly": [x0, y0, x1, y0, x1, y1, x0, y1],
        }

    # Table 1 ends at y=90; stacked captions at y=102..114 and y=116..128; Table 2 starts at y=132.
    # Individually, caption 1 is closer to Table 1 (12 vs 18), but as a cluster (y=102..128)
    # it is closer to Table 2 (4 vs 12) and should attach together to Table 2.
    page = {
        "layout_dets": [
            det(5, 50, 10, 400, 90),
            det(6, 50, 102, 300, 114),
            det(6, 300, 116, 400, 128),
            det(5, 50, 132, 400, 220),
        ]
    }
    model = PdfMagicModel(page, 1.0)
    tables = model.get_tables()
    by_top = sorted(tables, key=lambda t: t["table_body"]["bbox"][1])
    assert len(by_top[0]["table_caption_list"]) == 0
    assert len(by_top[1]["table_caption_list"]) == 2
