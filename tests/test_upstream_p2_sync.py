from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from pypdf import PdfReader

from rapid_doc._pagination_image import (
    _FOLD_PAGE_KEY,
    is_baseline_jpeg,
    jpeg_draft_divisor,
    normalized_image_with_meta,
)
from rapid_doc._pagination_wide_folds import find_wide_folds
from rapid_doc._vendor.docvortex_core.document.pdf.long_page_vector import PaginationLimitError
from rapid_doc.backend import ort_runtime
from rapid_doc.model.common.image import resize_ocr_batch, resize_ocr_line
from rapid_doc.pdf_pagination import prepare_image_pdf, prepare_long_page_pdf
from rapid_doc.utils import guess_suffix_or_lang


def _encode_jpeg(size=(64, 48), *, progressive=False, orientation=None) -> bytes:
    img = Image.new("RGB", size, color=(240, 235, 230))
    buf = BytesIO()
    kwargs = {"format": "JPEG", "quality": 85, "progressive": progressive}
    if orientation is not None:
        exif = img.getexif()
        exif[274] = orientation
        kwargs["exif"] = exif.tobytes()
    img.save(buf, **kwargs)
    return buf.getvalue()


def _make_wide_foldout_rgb(
    width: int = 1500,
    height: int = 600,
    fold_xs=(500, 1000),
    *,
    cross_fold_line: bool = False,
    two_row_gap: bool = False,
) -> np.ndarray:
    """Synthetic 3-panel foldout on light paper with crisp vertical creases and panel text bands."""
    rgb = np.full((height, width, 3), 245, dtype=np.uint8)
    for x in fold_xs:
        rgb[:, x : x + 2] = 60
    panels = (0, *fold_xs, width)
    for start, end in zip(panels, panels[1:]):
        for line_idx, y in enumerate(range(40, height - 40, 18)):
            if two_row_gap and 220 <= y <= 380:
                continue
            shift = (line_idx * 5) % 13
            for x in range(start + 50 + shift, end - 50, 17):
                rgb[y : y + 8, x : x + 5] = 35
    if cross_fold_line:
        rgb[height // 2 : height // 2 + 4, 20 : width - 20] = 20
    return rgb


# =============================================================================
# P2-1: Magika unknown -> 64 KiB JPEG header fallback
# =============================================================================

def test_p2_1_jpeg_header_fallback_bytes_and_path(monkeypatch, tmp_path):
    class _UnknownMagika:
        def _res(self):
            return SimpleNamespace(prediction=SimpleNamespace(output=SimpleNamespace(label="unknown")))

        def identify_bytes(self, _data):
            return self._res()

        def identify_path(self, _path):
            return self._res()

    monkeypatch.setattr(guess_suffix_or_lang, "_get_magika", lambda: _UnknownMagika())

    jpg_bytes = _encode_jpeg((32, 32))
    assert guess_suffix_or_lang.guess_suffix_by_bytes(jpg_bytes) == "jpeg"

    jpg_path = tmp_path / "sample.bin"
    jpg_path.write_bytes(jpg_bytes)
    assert guess_suffix_or_lang.guess_suffix_by_path(jpg_path) == "jpeg"

    # Truncated/corrupted JPEG magic must remain unknown.
    bad_bytes = b"\xff\xd8\xff\x00not_a_jpeg"
    assert guess_suffix_or_lang.guess_suffix_by_bytes(bad_bytes) == "unknown"


# =============================================================================
# P2-2: Oversized baseline JPEG draft() decoding within pixel budget
# =============================================================================

def test_p2_2_baseline_jpeg_draft_decode_and_exif_aspect():
    baseline = _encode_jpeg((800, 600), progressive=False)
    progressive = _encode_jpeg((800, 600), progressive=True)
    assert is_baseline_jpeg(baseline) is True
    assert is_baseline_jpeg(progressive) is False
    assert is_baseline_jpeg(b"\x89PNG\r\n\x1a\n") is False

    # 800x600 = 480,000 px > 200,000 px budget -> draft divisor 2 (400x300 = 120,000 px).
    divisor, orig = jpeg_draft_divisor(baseline, max_pixels=200_000, max_source_pixels=1_000_000)
    assert divisor == 2
    assert orig == (800, 600)

    rgb, _, original_size, used_divisor = normalized_image_with_meta(
        baseline, max_pixels=200_000, max_source_pixels=1_000_000
    )
    with rgb:
        assert used_divisor == 2
        assert original_size == (800, 600)
        assert rgb.width * rgb.height <= 200_000

    # EXIF orientation 6 (90° CW) keeps upright original_size swapped to (600, 800).
    rotated = _encode_jpeg((800, 600), progressive=False, orientation=6)
    rgb_rot, _, rot_orig, rot_div = normalized_image_with_meta(
        rotated, max_pixels=200_000, max_source_pixels=1_000_000
    )
    with rgb_rot:
        assert rot_div == 2
        assert rot_orig == (600, 800)

    # Exceeding max_source_pixels still fails fast with PaginationLimitError.
    with pytest.raises(PaginationLimitError):
        jpeg_draft_divisor(baseline, max_pixels=200_000, max_source_pixels=300_000)


# =============================================================================
# P2-3: Wide foldout horizontal pagination + fold-panel guard
# =============================================================================

def test_p2_3_wide_foldouts_detect_paginate_and_reject_ambiguous():
    fold_rgb = _make_wide_foldout_rgb()
    cuts = find_wide_folds(fold_rgb.tobytes(), 1500, 600)
    assert cuts is not None and len(cuts) == 4
    assert cuts[0] == 0 and cuts[-1] == 1500
    assert abs(cuts[1] - 500) <= 2 and abs(cuts[2] - 1000) <= 2

    # Horizontal rule crossing fold margin must veto splitting.
    crossed = _make_wide_foldout_rgb(cross_fold_line=True)
    assert find_wide_folds(crossed.tobytes(), 1500, 600) is None

    # 2-row stacked layout with wide horizontal gap across all panels must veto splitting.
    two_row = _make_wide_foldout_rgb(two_row_gap=True)
    assert find_wide_folds(two_row.tobytes(), 1500, 600) is None

    # End-to-end prepare_image_pdf -> 3-page horizontal foldout PDF tagged with /DocVortexFoldPanel.
    buf = BytesIO()
    Image.fromarray(fold_rgb).save(buf, format="PNG")
    prepared = prepare_image_pdf(buf.getvalue())
    assert prepared.prepared is True
    assert prepared.axis == "x"
    assert len(prepared.source_x_ranges_px) == 3

    reader = PdfReader(BytesIO(prepared.pdf_bytes))
    assert len(reader.pages) == 3
    assert all(page.get(_FOLD_PAGE_KEY) == 1 for page in reader.pages)

    # Re-submitting fold-tagged pages to prepare_long_page_pdf must never re-split vertically.
    rechecked = prepare_long_page_pdf(prepared.pdf_bytes, target_aspect_ratio=0.5)
    assert rechecked.reason == "not_long"


# =============================================================================
# P2-4: OCR recognition batch tensor preallocation parity
# =============================================================================

def test_p2_4_resize_ocr_batch_matches_single_line_stack():
    rng = np.random.default_rng(42)
    imgs = [
        rng.integers(0, 256, size=(32, 90, 3), dtype=np.uint8),
        rng.integers(0, 256, size=(48, 220, 3), dtype=np.uint8),
        rng.integers(0, 256, size=(24, 300, 3), dtype=np.uint8),
    ]
    batch_w = 320
    expected = np.stack([resize_ocr_line(img, 3, 48, batch_w) for img in imgs])
    actual = resize_ocr_batch(imgs, 3, 48, batch_w)
    assert actual.dtype == np.float32
    assert actual.shape == expected.shape
    assert np.array_equal(actual, expected)


# =============================================================================
# P2-5: ORT DirectML / macOS WebGPU warning suppression
# =============================================================================

def test_p2_5_ort_dml_sets_default_logger_severity_on_win32(monkeypatch):
    severities = []

    class _FakeSession:
        def __init__(self, path, sess_options=None, providers=None):
            self._providers = ["DmlExecutionProvider", "CPUExecutionProvider"]

        def get_providers(self):
            return self._providers

    monkeypatch.setattr(ort_runtime.sys, "platform", "win32")
    monkeypatch.setattr(ort_runtime.ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(ort_runtime.ort, "set_default_logger_severity", lambda level: severities.append(level))
    monkeypatch.setattr(ort_runtime, "_SerializedSession", lambda path, opts, prov, lock: _FakeSession(path, opts, prov))

    opts = ort_runtime.ort.SessionOptions()
    session = ort_runtime.create_gpu_session("dummy.onnx", opts, "dml")
    assert "DmlExecutionProvider" in session.get_providers()
    assert severities == [3]

    # macOS WebGPU warning filter is a clean no-op on non-darwin platforms.
    with ort_runtime._filter_macos_webgpu_registration_warning():
        pass
