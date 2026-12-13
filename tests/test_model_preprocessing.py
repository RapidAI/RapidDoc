from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from rapid_doc.model.formula.rapid_formula_self.model_handler.pp_formulanet_plus.pre_process import (
    PPPreProcess as FormulaPreprocess,
)
from rapid_doc.model.layout.rapid_layout_self.inference_engine.onnxruntime.main import (
    OrtInferSession,
)
from rapid_doc.model.layout.rapid_layout_self.model_handler.pp_doclayout.main import (
    ModelType,
    PPDocLayoutModelHandler,
)
from rapid_doc.model.layout.rapid_layout_self.model_handler.pp_doclayout.main import (
    PPPreProcess as LayoutPreprocess,
)


def test_packing_tracks_calibration_fallback():
    engine = OrtInferSession.__new__(OrtInferSession)
    engine.session = Mock()
    for provider in ("CUDAExecutionProvider", "DmlExecutionProvider", "WebGpuExecutionProvider"):
        engine.session.get_providers.return_value = [provider, "CPUExecutionProvider"]
        assert engine.pack_gpu_input
    engine.session.get_providers.return_value = ["CPUExecutionProvider"]
    assert not engine.pack_gpu_input


@pytest.mark.parametrize("kind", [
    ModelType.PP_DOCLAYOUTV2, ModelType.PP_DOCLAYOUTV3, ModelType.PP_DOCLAYOUTV4,
    ModelType.PP_DOCLAYOUT_L, ModelType.PP_DOCLAYOUT_S,
])
def test_layout_batch_matches_individual_tensors(kind):
    size = (64, 80)
    handler = PPDocLayoutModelHandler.__new__(PPDocLayoutModelHandler)
    handler.img_size = size
    handler.pp_preprocess = prep = LayoutPreprocess(size, kind)
    handler.session = lambda data, scales: (data, scales)
    rng = np.random.default_rng(47)
    image = rng.integers(256, size=(135, 201, 3), dtype=np.uint8)
    images = [image, image[:, ::-1], np.rot90(image), image[:32, :58].astype(np.float32)]
    batch, scales = handler._infer(images)
    handler.session.pack_gpu_input = True
    packed, packed_scales = handler._infer(images)
    np.testing.assert_array_equal(packed, batch)
    np.testing.assert_array_equal(packed_scales, scales)
    assert batch.dtype == packed.dtype == np.float32
    if prep.identity_normalization:
        assert batch.flags.c_contiguous and packed.flags.c_contiguous
    for index, img in enumerate(images):
        expected = prep.normalize(cv2.resize(img, size[::-1], interpolation=cv2.INTER_CUBIC))
        expected = expected.transpose(2, 0, 1).astype(np.float32)
        np.testing.assert_array_equal(batch[index], expected)
        np.testing.assert_array_equal(prep(img)[0], expected)
        np.testing.assert_array_equal(scales[index], np.float32(np.divide(size, img.shape[:2])))


def original_crop(image):
    gray = np.array(image.convert("L"))
    if gray.min() == gray.max():
        return image
    values = (gray - gray.min()) / (gray.max() - gray.min()) * 255
    coords = cv2.findNonZero(255 * (values < 200).astype(np.uint8))
    x, y, w, h = cv2.boundingRect(coords)
    return image.crop((x, y, x + w, y + h))


@pytest.mark.parametrize("size", [(384, 384), (67, 81)])
def test_formula_crop_normalization_and_padding(size):
    prep = FormulaPreprocess(size)
    rng = np.random.default_rng(42)
    ramp = np.arange(256, dtype=np.uint8).reshape(16, 16)
    images = [
        np.full((17, 59, 3), 255, np.uint8),
        np.repeat(ramp[:, :, None], 3, axis=2),
        rng.integers(18, 243, size=(81, 187, 3), dtype=np.uint8)[:, ::-1],
        np.pad(np.full((5, 21, 3), 37, np.uint8), ((3, 5), (19, 7), (0, 0)), constant_values=241),
    ]
    actual = prep(images)
    assert len(actual) == len(images)
    prep.uni_mer_net_img_decode.crop_margin = original_crop
    for result, img in zip(actual, prep.uni_mer_net_img_decode(images)):
        mean = np.full((1, 1, 3), 0.7931, dtype=np.float32)
        std = np.full((1, 1, 3), 0.1738, dtype=np.float32)
        bgr = (img.astype(np.float32) * (1 / 255.0) - mean) / std
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        expected = np.pad(gray, [(0, -n % 16) for n in gray.shape], constant_values=1)
        assert result.flags.c_contiguous and result.dtype == np.float32
        np.testing.assert_array_equal(result, expected[None, None])
