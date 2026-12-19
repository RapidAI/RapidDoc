"""Exercise the CUDA replay protocol without a GPU or model weights."""

import threading
from unittest.mock import Mock

import numpy as np
import pytest

from rapid_doc.model.formula.rapid_formula_self.inference_engine.onnxruntime.rapidformula_cuda import (
    CudaDecoder,
    _cuda_batch_width,
    _stop,
)


def test_cuda_batch_width(monkeypatch):
    key = "RAPIDDOC_FORMULA_CUDA_BATCH"
    monkeypatch.delenv(key, raising=False)
    assert _cuda_batch_width() == 8
    for n in (1, 2, 4, 8, 16, 32):
        monkeypatch.setenv(key, str(n))
        assert _cuda_batch_width() == n
    for invalid in ("", "0", "3", "64"):
        monkeypatch.setenv(key, invalid)
        with pytest.raises(ValueError):
            _cuda_batch_width()


@pytest.mark.parametrize("width", [8, 16, 32])
def test_cuda_dispatch_preserves_order(width):
    from rapid_doc.model.formula.rapid_formula_self.main import RapidFormula

    model = RapidFormula.__new__(RapidFormula)
    model.session = Mock()
    model.session.decoder_worker.supports_batch = True
    model.session.decoder_worker.default_batch_size = width
    model.load_img = lambda i: np.zeros(i)
    model.model_handler = Mock(side_effect=lambda imgs: [img.size for img in imgs])
    sizes = list(range(1, width + 2))
    assert model(sizes) == sizes
    assert [len(c.args[0]) for c in model.model_handler.call_args_list] == [width, 1]
    assert model.model_handler.call_args_list[0].args[0][0].size == width + 1
    assert model([1, 2], batch_size=1) == [1, 2]
    assert model.model_handler.call_count == 4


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


def test_explicit_cuda_batch_overrides_environment(decoder, monkeypatch):
    from rapid_doc.model.formula.rapid_formula_self.main import RapidFormula

    def batch(ptr, maps, count, width, tokens, positions, draft, ids, sizes):
        assert width == count
        for i in range(count):
            sizes[i] = 2
            ids[i * 2561] = 0
            ids[i * 2561 + 1] = 2
        return 0

    decoder._batch = Mock(side_effect=batch)
    model = RapidFormula.__new__(RapidFormula)
    model.session = Mock(decoder_worker=decoder)
    model.load_img = lambda x: x
    model.model_handler = decoder.decode_batch
    images = [np.zeros((144, 2048), np.float32)] * 32
    monkeypatch.setenv("RAPIDDOC_FORMULA_CUDA_BATCH", "invalid")
    model(images, batch_size=32)
    monkeypatch.setenv("RAPIDDOC_FORMULA_CUDA_BATCH", "1")
    model(images, batch_size=16)
    monkeypatch.setenv("RAPIDDOC_FORMULA_CUDA_BATCH", "4")
    model(images[:8])
    assert [call.args[3] for call in decoder._batch.call_args_list] == [32, 16, 16, 4, 4]


def test_cuda_batch_uses_original_row_indices_and_variable_lengths(decoder):
    def batch(ptr, maps, count, width, tokens, positions, draft, ids, sizes):
        assert (count, width) == (3, 3)
        for i, row in enumerate(([0, 4, 5, 2], [0, 6, 2], [0, 7])):
            sizes[i] = len(row)
            for j, token in enumerate(row):
                ids[i * 2561 + j] = token
        return 0

    decoder._batch = batch
    decoder._table = np.arange(20) + 10
    rows = decoder.decode_batch([np.zeros((144, 2048), np.float32)] * 3)
    assert [r.tolist() for r in rows] == [[10, 14, 15, 12], [10, 16, 12], [10, 17]]


@pytest.mark.parametrize("status", [0, -2])
def test_cuda_batch_rejects_incomplete_output(decoder, status):
    decoder._batch = Mock(return_value=status)
    with pytest.raises(RuntimeError, match="CUDA batch failed"):
        decoder.decode_batch([np.zeros((144, 2048), np.float32)])
