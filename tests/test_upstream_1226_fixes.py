"""Regression tests for 2026-12-26 OmniDocBench bug fixes and upstream syncs."""

from __future__ import annotations

import io
import zipfile
import numpy as np

from rapid_doc.backend.pipeline.seals import (
    collect_red_seals_for_tables,
    is_red_seal,
    prepare_seal_ocr_image,
    table_seal_mask,
)
from rapid_doc.model.formula.fix_utils import fix_pp_formulanet_latex
from rapid_doc.model.layout.rapid_layout_self.model_handler.pp_doclayout.rectify import (
    EXCLUDED_MODERATION_LABELS,
    plan_page_correction,
    rectify_page_image,
)
from rapid_doc.utils.enum_class import CategoryId
from rapid_doc.utils.model_utils import get_res_list_from_layout_res
from rapid_doc._vendor.docvortex_core.analyzers.native.office.docx.package_normalizer import (
    normalize_docx_package,
)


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


def test_seal_excluded_from_table_layout_image_list():
    page = np.full((200, 200, 3), 255, dtype=np.uint8)
    layout_res = [
        {"category_id": CategoryId.TableBody, "original_label": "table", "poly": [10, 10, 190, 10, 190, 190, 10, 190]},
        {"category_id": CategoryId.ImageBody, "original_label": "seal", "poly": [40, 40, 120, 40, 120, 120, 40, 120]},
    ]
    _, tables, _ = get_res_list_from_layout_res(layout_res, page)
    assert len(tables) == 1
    assert "layout_image_list" not in tables[0]


def test_prepare_seal_ocr_image_whitens_dark_text_under_red_seal():
    # BGR image: white bg, red seal band (B=40, G=40, R=230), plus dense alternating dark gray strokes.
    bgr = np.full((60, 60, 3), 255, dtype=np.uint8)
    bgr[5:25, 5:55] = (40, 40, 230)  # red seal
    for y in range(28, 56, 2):
        for x in range(6, 54, 4):
            bgr[y, x : x + 2] = (50, 50, 50)
    assert is_red_seal(bgr[:, :, ::-1])
    cleaned = prepare_seal_ocr_image(bgr, (10, 10, 70, 70), [(0, 0, 100, 100)])
    # Dark gray strokes become pure white (255, 255, 255), red channel stays strong
    assert tuple(cleaned[28, 6]) == (255, 255, 255)
    assert int(cleaned[10, 10, 2]) == 255 and int(cleaned[10, 10, 0]) < 80
    # Non-overlapping table leaves image untouched
    untouched = prepare_seal_ocr_image(bgr, (10, 10, 70, 70), [(200, 200, 300, 300)])
    assert np.array_equal(untouched, bgr)


def test_table_seal_mask_whitens_light_red_stamp_and_respects_competing_red():
    page_rgb = np.full((120, 120, 3), 255, dtype=np.uint8)
    # Red seal overlapping table at [40..80, 40..80]: light red stamp (240, 140, 140)
    page_rgb[45:75, 45:75] = (240, 140, 140)
    # Black text pixel inside seal must NOT be masked
    page_rgb[60, 60] = (20, 20, 20)
    layout_res = [
        {"category_id": CategoryId.TableBody, "original_label": "table", "poly": [10, 10, 110, 10, 110, 110, 10, 110]},
        {"category_id": CategoryId.ImageBody, "original_label": "seal", "poly": [40, 40, 80, 40, 80, 80, 40, 80]},
    ]
    stamps = collect_red_seals_for_tables(layout_res, page_rgb)
    assert len(stamps) == 1
    crop = page_rgb[10:110, 10:110]
    mask = table_seal_mask(crop, (10, 10, 110, 110), (10, 10, 110, 110), stamps)
    assert mask is not None
    assert bool(mask[40, 40]) is True   # (50, 50) in page -> light red stamp masked
    assert bool(mask[50, 50]) is False  # (60, 60) in page -> black text preserved

    # Add competing red text outside seal -> whole mask disabled
    page_with_red = page_rgb.copy()
    page_with_red[15:20, 15:20] = (220, 30, 30)
    assert table_seal_mask(page_with_red[10:110, 10:110], (10, 10, 110, 110), (10, 10, 110, 110), stamps) is None


def _make_docx_zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_docx_ruby_base_runs_unwrapped_for_relocated_and_utf16_parts():
    xml_body = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body><w:p>"
        "<w:r><w:rPr><w:b/></w:rPr><w:t>前</w:t>"
        "<w:ruby><w:rt><w:r><w:t>hàn</w:t></w:r></w:rt>"
        "<w:rubyBase><w:r><w:t>汉</w:t></w:r></w:rubyBase></w:ruby>"
        "<w:t>后</w:t></w:r>"
        "</w:p></w:body></w:document>"
    )
    raw = _make_docx_zip({
        "[Content_Types].xml": b'<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>',
        "custom/body.xml": xml_body.encode("utf-16"),  # UTF-16 with BOM + outside word/
    })
    normalized = normalize_docx_package(raw)
    with zipfile.ZipFile(io.BytesIO(normalized), "r") as zf:
        out_xml = zf.read("custom/body.xml").decode("utf-8")
    assert "rubyBase" not in out_xml
    assert "hàn" not in out_xml
    assert "<w:t>前</w:t>" in out_xml
    assert "<w:t>汉</w:t>" in out_xml
    assert "<w:t>后</w:t>" in out_xml
