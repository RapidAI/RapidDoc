"""Regression tests for Batch 1 (P0) upstream sync from MinerU 4.5.2 and DocVortex 0.9.2+."""

from __future__ import annotations

import re
from string import ascii_letters

import pytest

from rapid_doc.model.formula import fix_utils
from rapid_doc.model.formula.rapid_formula_self.model_handler.pp_formulanet_plus.post_process import (
    UniMERNetDecode,
)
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
