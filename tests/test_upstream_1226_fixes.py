"""Regression tests for 2026-12-26 OmniDocBench bug fixes and upstream syncs."""

from __future__ import annotations

import io
import zipfile
import numpy as np

from rapid_doc.model.formula.fix_utils import fix_pp_formulanet_latex
from rapid_doc.model.layout.rapid_layout_self.model_handler.pp_doclayout.rectify import (
    EXCLUDED_MODERATION_LABELS,
    plan_page_correction,
    rectify_page_image,
)
from rapid_doc.utils.enum_class import CategoryId
from rapid_doc.utils.model_utils import get_res_list_from_layout_res


def _rect_quad(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _tilted_quad(x0: float, y0: float, x1: float, y1: float, deg: float) -> list[list[float]]:
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    pts = []
    for x, y in _rect_quad(x0, y0, x1, y1):
        dx, dy = x - cx, y - cy
        pts.append([cx + c * dx - s * dy, cy + s * dx + c * dy])
    return pts


def test_v4_rectify_guard_ignores_slanted_image_boxes_on_straight_page():
    # Mirrors jiaocaineedrop_jiaocai_needrop_en_1175: straight text/header/footer + large slanted image boxes.
    img = np.full((1000, 720, 3), 255, dtype=np.uint8)
    corr = plan_page_correction(img.shape, [-1.71, 1.0, -2.81, -0.001, 0.016])
    assert corr is not None and corr.homography is not None and corr.shear_dominant

    quads = np.asarray(
        [
            _rect_quad(100, 50, 620, 90),     # header (straight)
            _rect_quad(360, 400, 520, 680),   # text (straight)
            _rect_quad(150, 920, 580, 960),   # footer (straight)
            _tilted_quad(60, 180, 660, 880, 1.5),  # large slanted illustration (image)
            _tilted_quad(100, 550, 650, 890, 1.5), # another slanted illustration (image)
        ],
        dtype=np.float64,
    )
    labels = np.asarray([0, 1, 2, 3, 3], dtype=np.int64)  # 3 == image
    assert rectify_page_image(img, corr, quads=quads, labels=labels, excluded_label_ids=[3]) is None


def test_v4_rectify_still_rectifies_genuinely_tilted_text_page():
    img = np.full((1000, 720, 3), 255, dtype=np.uint8)
    corr = plan_page_correction(img.shape, [2.2, 1.0, -0.2, 0.001, 0.002])
    assert corr is not None and corr.homography is not None
    quads = np.asarray(
        [
            _tilted_quad(80, 100, 620, 260, -2.2),
            _tilted_quad(80, 300, 620, 480, -2.2),
            _tilted_quad(80, 520, 620, 700, -2.2),
        ],
        dtype=np.float64,
    )
    labels = np.asarray([1, 1, 1], dtype=np.int64)
    rectified = rectify_page_image(img, corr, quads=quads, labels=labels, excluded_label_ids=[3])
    assert rectified is not None and rectified.correction.homography is not None


def test_textcircled_preserved_and_nonstandard_circled_normalized():
    s = r"\textcircled{a} x + \textcircled{b} y + \textcircled{c} z"
    assert fix_pp_formulanet_latex(s) == s
    assert fix_pp_formulanet_latex(r"\circled{1} + \circled{c}") == r"\textcircled{1} + \textcircled{c}"
