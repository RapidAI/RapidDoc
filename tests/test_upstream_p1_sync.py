import numpy as np
import pytest
from PIL import Image

from rapid_doc.backend.pipeline.analyze_utils import (
    _run_ocr_det_batch,
    _run_ocr_rec_postprocess,
)
from rapid_doc.backend.pipeline.page_orientation import (
    rectified_page,
    restore_rectified_coordinates,
)
from rapid_doc.model.formula.fix_utils import (
    REPEAT_HISTORY,
    has_repeating_tail,
    is_quad_spacing_loop,
)
from rapid_doc.model.formula.rapid_formula_self.inference_engine.onnxruntime.rapidformula_cuda import (
    _stop,
)
from rapid_doc.model.layout.rapid_layout_self.model_handler.pp_doclayout.rectify import (
    build_page_homography,
    keystone_deg,
    plan_page_correction,
    project_v4_rows,
    rectify_page_image,
    split_roll,
    transform_points_projective,
)
from rapid_doc.model.ocr.runtime.ch_ppocr_det.utils import DBPostProcess
from rapid_doc.utils.enum_class import CategoryId


# =============================================================================
# P1-1: Formula mid-decode loop early-stopping
# =============================================================================

def test_p1_1_quad_spacing_loop():
    assert is_quad_spacing_loop([82, 2189] * 128) is True
    assert is_quad_spacing_loop([2189, 82] * 128) is True
    broken = [82, 2189] * 128
    broken[20] = 51
    assert is_quad_spacing_loop(broken) is False
    assert is_quad_spacing_loop([82, 2189] * 64) is False


def test_p1_1_has_repeating_tail_and_protections():
    # 1. Unclosed \begin{ accumulation (>= 16 unclosed begins).
    unclosed = [
        82 if i % 16 == 0 else (2601 if i % 16 == 1 else (113 if i % 16 == 2 else 100 + (i % 16)))
        for i in range(768)
    ]
    assert has_repeating_tail(unclosed) is True

    # 2. Vocab collapse + repeated 8-gram (>= 16 occurrences in 256 tail).
    collapse = [100 + (i % 64) for i in range(512)] + [100, 101, 102, 103, 104, 105, 106, 107] * 32
    assert has_repeating_tail(collapse) is True

    # 3. Long period (period = 48) repeating over >= 512 after a perturbed prefix.
    long_period = [200 + (i % 48) for i in range(256)] + [200 + (i % 48) for i in range(768)]
    long_period[0] = 205
    long_period[1] = 204
    assert len(long_period) == REPEAT_HISTORY
    assert has_repeating_tail(long_period) is True

    # 4. Matrix/alignment protection: '&' (28) in last 128 without >=2 '=' and >=2 env pairs.
    matrix = [28 if i % 8 == 0 else 300 + (i % 8) for i in range(768)]
    assert has_repeating_tail(matrix) is False

    # 5. Valid derivation introducing a new token in tail.
    valid = [400 + (i % 40) for i in range(512)] + [400 + (i % 8) for i in range(255)] + [9999]
    assert has_repeating_tail(valid) is False


def test_p1_1_cuda_stop_checkpoint_via_compact_table():
    table = [0, 82, 2, 2189] + [500 + i for i in range(4, 100)]
    history = [0] + [10 + (i % 48) for i in range(256)] + [10 + (i % 48) for i in range(768)]
    history[1] = 15
    history[2] = 14
    assert len(history) == 1025  # pos = 1024
    # Crossing the 1024 checkpoint (prev_len=1021, iteration=1 not multiple of 6).
    assert _stop(history, iteration=1, prev_len=1021, table=table) is True
    # Already past the checkpoint boundary without crossing a new 256 boundary.
    assert _stop(history, iteration=1, prev_len=1025, table=table) is False


# =============================================================================
# P1-2: OCR empty-text-crop probability map contour rescoring
# =============================================================================

def _make_curved_prob_map(size: int = 128) -> np.ndarray:
    """Create an L-shaped contour whose minAreaRect is mostly empty (fast score < 0.6)
    while its exact contour interior has high probability (slow score > 0.85)."""
    pred = np.zeros((1, 1, size, size), dtype=np.float32)
    pred[0, 0, 24:32, 24:104] = 0.88
    pred[0, 0, 24:104, 24:32] = 0.88
    return pred


def test_p1_2_db_postprocess_rescore_empty_recovers_tilted_line():
    pred = _make_curved_prob_map(128)
    post = DBPostProcess(thresh=0.3, box_thresh=0.6, unclip_ratio=1.5, score_mode="fast")
    segmentation = pred > post.thresh

    fast_boxes, _ = post.boxes_from_bitmap(pred[0, 0], segmentation[0, 0], 128, 128, rescore=False)
    assert len(fast_boxes) == 0

    slow_boxes, _ = post.boxes_from_bitmap(pred[0, 0], segmentation[0, 0], 128, 128, rescore=True)
    assert len(slow_boxes) == 1

    rescored_boxes, rescored_scores = post.rescore_empty(pred, (128, 128))
    assert len(rescored_boxes) == 1
    assert rescored_scores[0] >= 0.85


def test_p1_2_det_batch_only_rescores_unmasked_text_and_rec_isolates_recovered(monkeypatch):
    captured_recovered_keys = []

    class _FakeOCRModel:
        def det_batch_predict(self, batch_images, det_batch_size, recovered_boxes=None):
            captured_recovered_keys.append(
                sorted(recovered_boxes.keys()) if recovered_boxes is not None else None
            )
            results = []
            for idx in range(len(batch_images)):
                if recovered_boxes is not None and idx in recovered_boxes:
                    recovered_boxes[idx] = [
                        np.array([[10, 10], [90, 10], [90, 30], [10, 30]], dtype=np.float32)
                    ]
                results.append(([], 0.0))
            return results

    class _FakeAtomManager:
        def __init__(self, model):
            self._model = model

        def get_atom_model(self, **kwargs):
            return self._model

    img = np.full((120, 200, 3), 255, dtype=np.uint8)
    layout_res = []
    ocr_res_all_page = [
        {
            "ocr_res_list": [
                {
                    "poly": [0, 0, 100, 0, 100, 40, 0, 40],
                    "category_id": CategoryId.Text,
                    "original_label": "text",
                    "original_order": 0,
                },
                {
                    "poly": [0, 50, 100, 50, 100, 90, 0, 90],
                    "category_id": CategoryId.Title,
                    "original_label": "paragraph_title",
                    "original_order": 1,
                },
            ],
            "lang": "ch",
            "ocr_enable": True,
            "np_img": img,
            "single_page_mfdetrec_res": [],
            "checkbox_res": [],
            "layout_res": layout_res,
            "page_idx": 0,
        }
    ]

    _run_ocr_det_batch(ocr_res_all_page, _FakeAtomManager(_FakeOCRModel()), {"Det.rec_batch_num": 4})
    # Only index 0 (unmasked CategoryId.Text) is eligible for contour rescoring.
    assert captured_recovered_keys == [[0]]
    assert len(layout_res) == 1
    assert layout_res[0].get("_recovered") is True

    # Now verify _run_ocr_rec_postprocess isolates _recovered items into a separate OCR-rec call.
    rec_calls = []

    class _FakeRecModel:
        def ocr(self, img_list, det=False, tqdm_enable=True):
            rec_calls.append(len(img_list))
            return [[(f"txt_{i}", 0.95) for i in range(len(img_list))]]

    class _FakeSingleton:
        def get_atom_model(self, **kwargs):
            return _FakeRecModel()

    monkeypatch.setattr(
        "rapid_doc.backend.pipeline.analyze_utils.AtomModelSingleton",
        lambda: _FakeSingleton(),
    )

    normal_item = {
        "category_id": CategoryId.OcrText,
        "np_img": np.zeros((20, 40, 3), dtype=np.uint8),
        "lang": "ch",
        "poly": [0, 0, 40, 0, 40, 20, 0, 20],
    }
    recovered_item = {
        "category_id": CategoryId.OcrText,
        "np_img": np.zeros((20, 40, 3), dtype=np.uint8),
        "lang": "ch",
        "poly": [0, 30, 40, 30, 40, 50, 0, 50],
        "_recovered": True,
    }
    pages = [[normal_item, recovered_item]]
    _run_ocr_rec_postprocess(pages, {})
    assert rec_calls == [1, 1]
    assert normal_item["text"] == "txt_0"
    assert recovered_item["text"] == "txt_0"
    assert "_recovered" not in recovered_item


# =============================================================================
# P1-3: PP-DocLayoutV4 perspective/skew/shear rectification + quad projection
# =============================================================================

def _rotated_quad(cx: float, cy: float, w: float, h: float, deg: float) -> np.ndarray:
    rad = np.radians(deg)
    c, s = np.cos(rad), np.sin(rad)
    corners = np.array(
        [[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]],
        dtype=np.float64,
    )
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return corners @ rot.T + np.array([cx, cy])


def test_p1_3_plan_correction_aligned_veto_and_quarter_fallback():
    assert split_roll(92.5) == (1, 2.5)
    assert split_roll(-88.0) == (3, 2.0)
    assert keystone_deg((1000, 1000), 0.2, 0.0) > 5.0

    img = np.full((500, 400, 3), 240, dtype=np.uint8)
    aligned_quads = np.stack(
        [
            _rotated_quad(200, 100, 240, 50, 0.0),
            _rotated_quad(200, 250, 240, 50, 0.0),
            _rotated_quad(200, 400, 240, 50, 0.0),
        ]
    )
    labels = np.array([2, 2, 2], dtype=np.int64)

    # Aligned page vetoes spurious 6° roll during rectification.
    plan_skew = plan_page_correction((500, 400), [6.0, 0.96, 0.0, 0.0, 0.0])
    assert plan_skew is not None and plan_skew.homography is not None and plan_skew.rot90_k == 0
    assert rectify_page_image(img, plan_skew, aligned_quads, labels=labels) is None

    # Aligned page with 95° roll falls back to lossless rot90 (homography vetoed, rot90_k=3 kept).
    plan_quarter = plan_page_correction((500, 400), [95.0, 0.96, 0.0, 0.0, 0.0])
    assert plan_quarter is not None and plan_quarter.rot90_k == 3
    rect_q = rectify_page_image(img, plan_quarter, aligned_quads, labels=labels)
    assert rect_q is not None
    assert rect_q.correction.homography is None
    assert rect_q.correction.rot90_k == 3
    assert rect_q.np_image.shape[:2] == (400, 500)

    # Low confidence is always skipped.
    assert plan_page_correction((500, 400), [12.0, 0.5, 0.0, 0.0, 0.0]) is None
    assert build_page_homography((500, 400), [0.0, 0.99, 0.0, 0.0, 0.0]) is None


def test_p1_3_rectify_project_and_restore_roundtrip():
    img = np.full((500, 400, 3), 240, dtype=np.uint8)
    skewed_quads = np.stack(
        [
            _rotated_quad(200, 125, 220, 50, -8.0),
            _rotated_quad(200, 250, 220, 50, -8.0),
            _rotated_quad(200, 375, 220, 50, -8.0),
        ]
    )
    labels = np.array([2, 2, 2], dtype=np.int64)

    plan = plan_page_correction(img.shape, [8.0, 0.97, 0.0, 0.0, 0.0])
    assert plan is not None and plan.homography is not None
    rect = rectify_page_image(img, plan, skewed_quads, labels=labels)
    assert rect is not None
    assert rect.original_size == (400, 500)
    assert rect.np_image.ndim == 3 and rect.np_image.shape[2] == 3

    # Project synthetic V4 (N, 10) rows directly through rect.matrix (zero 2nd forward pass).
    q = skewed_quads[1]
    rows = np.array([[2.0, 0.95, *q.reshape(-1)]], dtype=np.float32)
    projected_rows, keep = project_v4_rows(rows, rect.matrix)
    assert keep.tolist() == [True]
    assert projected_rows.shape == rows.shape
    proj_quad = projected_rows[0, 2:10].reshape(4, 2)
    expected_quad, valid = transform_points_projective(q, rect.matrix)
    assert valid.all()
    assert np.allclose(proj_quad, expected_quad, atol=1e-3)

    # Restore rectified logical coordinates back to original page logical coordinates.
    orig_scale = 2.0
    orig_size = (200, 250)
    pil_orig = Image.fromarray(img)
    rect_info = {
        "img": rect.np_image,
        "matrix": rect.matrix,
        "scale_ratio": rect.scale_ratio,
    }
    rect_pil, rect_page_dict, rect_scale = rectified_page(
        pil_orig, {"size": list(orig_size), "ori_image_list": ["dummy"]}, rect_info, orig_scale
    )
    try:
        assert rect_page_dict["ori_image_list"] == []
        orig_pt = np.array([[100.0, 125.0]], dtype=np.float64)
        rect_px, valid_pt = transform_points_projective(orig_pt * orig_scale, rect.matrix)
        assert valid_pt.all()
        rect_pt = [float(rect_px[0, 0] / rect_scale), float(rect_px[0, 1] / rect_scale)]
        page_info = {
            "page_size": rect_page_dict["size"],
            "para_blocks": [
                {
                    "lines": [
                        {
                            "bbox": [rect_pt[0] - 4, rect_pt[1] - 3, rect_pt[0] + 4, rect_pt[1] + 3],
                            "bbox_fs": [rect_pt[0] - 4, rect_pt[1] - 3, rect_pt[0] + 4, rect_pt[1] + 3],
                            "polygon_points": [rect_pt],
                        }
                    ]
                }
            ],
        }
        restore_rectified_coordinates(page_info, orig_size, rect.matrix, orig_scale, rect_scale)
        assert page_info["page_size"] == list(orig_size)
        restored_pt = page_info["para_blocks"][0]["lines"][0]["polygon_points"][0]
        assert abs(restored_pt[0] - orig_pt[0, 0]) < 1e-3
        assert abs(restored_pt[1] - orig_pt[0, 1]) < 1e-3
    finally:
        rect_pil.close()
        pil_orig.close()


def test_p1_3_page_rectification_default_on_and_opt_out(monkeypatch):
    from rapid_doc.backend.pipeline.batch_analyze import BatchAnalyze

    monkeypatch.delenv("RAPIDDOC_PAGE_RECTIFICATION", raising=False)
    monkeypatch.delenv("USE_DOC_ORIENTATION_CLASSIFY", raising=False)

    # Default: V4 page_rectification is ON, legacy external orientation classifier stays OFF.
    default_ba = BatchAnalyze(None, 1, True, True)
    assert default_ba.page_rectification is True
    assert default_ba.use_doc_orientation_classify is False

    # Explicit layout_config["page_rectification"] = False disables it.
    disabled_ba = BatchAnalyze(None, 1, True, True, layout_config={"page_rectification": False})
    assert disabled_ba.page_rectification is False

    # Env var RAPIDDOC_PAGE_RECTIFICATION=false disables it when layout_config omits the key.
    monkeypatch.setenv("RAPIDDOC_PAGE_RECTIFICATION", "false")
    env_off_ba = BatchAnalyze(None, 1, True, True)
    assert env_off_ba.page_rectification is False

    # Explicit layout_config overrides env var.
    override_ba = BatchAnalyze(None, 1, True, True, layout_config={"page_rectification": True})
    assert override_ba.page_rectification is True
