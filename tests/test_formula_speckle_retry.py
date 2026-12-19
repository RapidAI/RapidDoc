from unittest.mock import Mock

import numpy as np
import pytest

from rapid_doc.backend.pipeline.batch_analyze import _clipped_inline_formula_bounds
from rapid_doc.model.formula.rapid_formula_self.model_handler.pp_formulanet_plus.main import (
    PPFormulaNetPlusModelHandler,
    _prepare_scan,
    _recovery_crops,
)


def test_prepare_scan_protects_clean_small_and_faded_crops():
    image = np.full((96, 96, 3), 255, np.uint8)
    image[20:70, 41:47] = 0
    image[72, 44] = 0
    assert _prepare_scan(image) is image
    image[::4, ::4] = 160
    image[::8, ::8] = 100
    original = image.copy()
    cleaned = _prepare_scan(image)
    assert cleaned[0, 0, 0] == 255
    np.testing.assert_array_equal(cleaned[20:70, 41:47], image[20:70, 41:47])
    np.testing.assert_array_equal(image, original)
    small = image[:63]
    assert _prepare_scan(small) is small
    image[image < 60] = 80
    assert _prepare_scan(image) is image


def _wide_formula():
    image = np.full((33, 171, 3), 255, np.uint8)
    image[10, :76] = image[10, 95:] = 0
    return image


def test_recovery_split_requires_clear_center_otherwise_stretch():
    image = _wide_formula()
    assert not _recovery_crops(image[:, :160])
    left, right = _recovery_crops(image)
    assert left.shape[1] == 86
    np.testing.assert_array_equal(np.hstack([left, right]), image)
    image[8, 85] = 0
    image[:, 0] = np.arange(33)[:, None] * 7
    stretched, = _recovery_crops(image)
    assert stretched.shape == (50, 171, 3)
    assert stretched[[0, 1, 2, -1], 0, 0].tolist() == [0, 4, 8, 224]


@pytest.mark.parametrize("second", [[0, 17, 2], [0, 17], [0, 2], [0] * 2560 + [2]])
def test_recovery_is_bounded_and_all_or_nothing(second):
    handler = PPFormulaNetPlusModelHandler.__new__(PPFormulaNetPlusModelHandler)
    handler.preprocess = lambda images: images
    handler.session = Mock()
    handler.session.predict_once.side_effect = [[0, 12, 2], second]
    original = np.array([0, 21])
    result = handler._recover(_wide_formula(), original)
    if len(second) == 3:
        assert result.tolist() == [0, 12, 17, 2]
    else:
        assert result is original
    assert handler.session.predict_once.call_count == 2


def test_batch_recovery_skips_completed_predictions_and_preserves_order():
    handler = PPFormulaNetPlusModelHandler.__new__(PPFormulaNetPlusModelHandler)
    handler.preprocess = lambda images: images
    handler.pp_postprocess = lambda rows: [row.tolist() for row in rows]
    handler.session = Mock(unified=True)
    handler.session.decode_crops.return_value = [np.array([0, 3, 2]), np.array([0, 4])]
    handler.session.predict_once.side_effect = [[0, 5, 2], [0, 6, 2]]
    images = [_wide_formula(), _wide_formula()]
    assert handler._recognize(images, recover=True) == [[0, 3, 2], [0, 5, 6, 2]]
    assert handler._recognize(images) == [[0, 3, 2], [0, 4]]
    assert handler.session.predict_once.call_count == 2


def test_inline_retry_recovers_only_a_connected_side_with_a_visible_gap():
    page = np.full((30, 130, 3), 255, dtype=np.uint8)
    page[5:24, 18:35] = 0
    page[5:24, 50:70] = 0
    assert _clipped_inline_formula_bounds(page, (30, 0, 100, 30), (15, 0, 115, 30)) == (17, 0, 100, 30)

    page[5:24, 98:104] = 0
    assert _clipped_inline_formula_bounds(page, (30, 0, 100, 30), (15, 0, 115, 30)) is None

    page[5:24, 98:104] = 255
    page[5:24, 28:30] = 255
    assert _clipped_inline_formula_bounds(page, (30, 0, 100, 30), (15, 0, 115, 30)) is None


@pytest.mark.parametrize("retry,accept", [(r"y=\frac{1}{2}", True), (" ", False)])
@pytest.mark.parametrize("repeated", [
    r"\mathrm{d}(" * 80,
    r"\mathrm{a}_{1} \mathrm{b}_{2} \mathbf{c}_{3} & " * 32,
])
def test_retry_requires_repetitive_output_and_distributed_speckles(retry, accept, repeated):
    clean = np.full((60, 90, 3), 255, dtype=np.uint8)
    clean[18:42, 42:47] = 0
    noisy = clean.copy()
    noisy[::4, ::4] = 100
    rows = [" & ".join(map(str, range(n, n + 4))) for n in range(0, 128, 4)]
    long_matrix = r"\begin{array}{cccc}" + r"\\".join(rows) + r"\end{array}"
    handler = PPFormulaNetPlusModelHandler.__new__(PPFormulaNetPlusModelHandler)
    handler._recognize = Mock(side_effect=[[repeated, repeated, long_matrix, "x"], [retry]])

    results = handler([clean, noisy, noisy, noisy])

    assert [result.rec_formula for result in results] == [
        repeated, retry if accept else repeated, long_matrix, "x",
    ]
    assert handler._recognize.call_count == 2
    cleaned = handler._recognize.call_args.args[0][0]
    assert np.all(cleaned[::4, 0] == 255)
    np.testing.assert_array_equal(cleaned[18:42, 42:47], noisy[18:42, 42:47])
