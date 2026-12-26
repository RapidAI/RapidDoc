"""Regression tests for 2026-12-26 OmniDocBench bug fixes and upstream syncs."""

from __future__ import annotations

from rapid_doc.model.formula.fix_utils import fix_pp_formulanet_latex


def test_textcircled_preserved_and_nonstandard_circled_normalized():
    s = r"\textcircled{a} x + \textcircled{b} y + \textcircled{c} z"
    assert fix_pp_formulanet_latex(s) == s
    assert fix_pp_formulanet_latex(r"\circled{1} + \circled{c}") == r"\textcircled{1} + \textcircled{c}"
