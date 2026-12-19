"""Exercise the CUDA replay protocol without a GPU or model weights."""

import threading
from unittest.mock import Mock

import numpy as np
import pytest

from rapid_doc.model.formula.rapid_formula_self.inference_engine.onnxruntime.rapidformula_cuda import (
    CudaDecoder,
    _stop,
)


@pytest.fixture
def decoder():
    d = object.__new__(CudaDecoder)
    d._lock = threading.Lock()
    d._cross = Mock()
    d._cross.run.return_value = np.zeros((12, 16, 144, 32), np.float32)
    d._table = np.arange(20)
    d._draft = np.arange(20)
    d._tokens = np.zeros((20, 512), np.float32)
    d._positions = np.zeros((128, 512), np.float32)
    d._ptr = None
    return d


def test_verified_prefix_and_restart(decoder):
    offsets = []

    def step(ptr, cross, emb, offset, out):
        offsets.append(offset)
        if offset == 0:
            out[:5] = [3, 8, 8, 8, 8]
            out[5:9] = [4, 5, 6, 7]
        else:
            out[:5] = [4, 5, 2, 7, 8]
        return 0

    decoder._step = step
    for _ in range(2):
        result = decoder(np.zeros((144, 2048), np.float32))
        assert result[0].tolist() == [[0, 3, 4, 5, 2]]
    assert offsets == [0, 1, 0, 1]


@pytest.mark.parametrize("index", [0, 5])
def test_bad_token(decoder, index):
    def step(ptr, cross, emb, offset, out):
        out[index] = -1
        return 0

    decoder._step = step
    with pytest.raises(ValueError, match="token"):
        decoder(np.zeros((144, 2048), np.float32))


def test_replay_failure(decoder):
    decoder._step = Mock(return_value=17)
    with pytest.raises(RuntimeError, match="17"):
        decoder(np.zeros((144, 2048), np.float32))


def test_repeat_and_length_limits():
    assert not _stop([3] * 96, 0)
    assert _stop([3] * 97, 0)
    assert _stop(list(range(20)) * 13, 6)
    assert _stop(list(range(2561)), 1)


def test_cuda_batch_uses_original_row_indices_and_variable_lengths(decoder):
    def batch(ptr, maps, count, width, tokens, positions, draft, ids, sizes):
        assert (count, width) == (3, 2)
        for i, row in enumerate(([0, 4, 5, 2], [0, 6, 2], [0, 7])):
            sizes[i] = len(row)
            for j, token in enumerate(row):
                ids[i * 2561 + j] = token
        return 0

    decoder._batch = batch
    decoder.batch_width = 2
    decoder._table = np.arange(20) + 10
    rows = decoder.decode_batch([np.zeros((144, 2048), np.float32)] * 3)
    assert [r.tolist() for r in rows] == [[10, 14, 15, 12], [10, 16, 12], [10, 17]]


@pytest.mark.parametrize("status", [0, -2])
def test_cuda_batch_rejects_incomplete_output(decoder, status):
    decoder._batch = Mock(return_value=status)
    decoder.batch_width = 4
    with pytest.raises(RuntimeError, match="CUDA batch failed"):
        decoder.decode_batch([np.zeros((144, 2048), np.float32)])
