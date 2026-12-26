from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from pypdf import PdfReader

from rapid_doc.backend import ort_runtime
from rapid_doc.model.common.image import resize_ocr_batch, resize_ocr_line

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
