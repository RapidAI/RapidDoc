import numpy as np
import pytest
from PIL import Image

from rapid_doc.model.formula.fix_utils import (
    REPEAT_HISTORY,
    has_repeating_tail,
    is_quad_spacing_loop,
)
from rapid_doc.model.formula.rapid_formula_self.inference_engine.onnxruntime.rapidformula_cuda import (
    _stop,
)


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
