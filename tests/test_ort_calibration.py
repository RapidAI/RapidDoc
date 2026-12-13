from concurrent.futures import ThreadPoolExecutor
import gc
from unittest.mock import Mock
from weakref import ref

import numpy as np
import pytest

from rapid_doc.backend import ort_calibration as cal, ort_runtime as rt


@pytest.fixture
def sessions(tmp_path, monkeypatch):
    monkeypatch.setenv("RAPID_DOC_CALIBRATION_DIR", str(tmp_path))
    monkeypatch.setenv("RAPID_DOC_CALIBRATION", "1")
    monkeypatch.setattr(cal, "_hardware", lambda: ["test"])
    monkeypatch.setattr(rt, "auto_device", lambda: "dml")
    gpu, cpu = Mock(), Mock()
    for session, provider in [(gpu, rt.DML), (cpu, rt.CPU)]:
        session.get_providers.return_value = [provider]
        session.run.return_value = [np.array([1.0])]
    monkeypatch.setattr(rt, "create_gpu_session", Mock(return_value=gpu))
    monkeypatch.setattr(rt.ort, "InferenceSession", Mock(return_value=cpu))
    return gpu, cpu


@pytest.mark.parametrize("gpu_ms,provider", [(8, rt.DML), (9.5, rt.CPU)])
def test_calibrate_once_and_reuse(monkeypatch, sessions, gpu_ms, provider):
    gpu, cpu = sessions
    measure = Mock(side_effect=[10, gpu_ms] * 2)
    monkeypatch.setattr(cal, "_measure", measure)
    session = rt.create_model_session(b"model", device="auto")
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda _: session.run(None, {}), range(6)))
    assert measure.call_count == 4
    assert session.get_providers() == [provider]
    assert gpu.run.call_count + cpu.run.call_count == 7
    assert rt.create_model_session(b"model", device="auto") is (gpu if provider == rt.DML else cpu)
    assert rt.create_gpu_session.call_count == (2 if provider == rt.DML else 1)
    assert rt.ort.InferenceSession.call_count == (1 if provider == rt.DML else 2)
    assert rt.create_model_session(b"new model", device="auto") is not cpu


def test_mismatch_falls_back_and_caches_cpu(sessions):
    gpu, cpu = sessions
    gpu.run.return_value = [np.array([2.0])]
    session = rt.create_model_session(b"model", device="auto")
    assert session.run(None, {}) is cpu.run.return_value
    assert rt.create_model_session(b"model", device="auto") is cpu
    assert rt.create_model_session(b"model", device="dml") is gpu


def test_sessions_constructed_together_reuse_first_decision(sessions, monkeypatch):
    gpu, cpu = sessions
    measure = Mock(side_effect=[10, 5])
    monkeypatch.setattr(cal, "_measure", measure)
    first = rt.create_model_session(b"model", device="auto")
    second = rt.create_model_session(b"model", device="auto")
    first.run(None, {})
    assert second.run(None, {}) is gpu.run.return_value
    assert measure.call_count == 2
    cpu.run.assert_called_once()


def test_probe_failure_is_transient(sessions, tmp_path):
    gpu, cpu = sessions
    gpu.run.side_effect = RuntimeError("driver")
    session = rt.create_model_session(b"model", device="auto", cpu_session=cpu)
    assert session.run(None, {}) is cpu.run.return_value
    rt.ort.InferenceSession.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_later_failure_is_not_retried(sessions, monkeypatch):
    gpu, cpu = sessions
    monkeypatch.setattr(cal, "_measure", Mock(side_effect=[10, 3] * 2))
    session = rt.create_model_session(b"model", device="auto")
    session.run(None, {})
    gpu.run.side_effect = RuntimeError("driver")
    with pytest.raises(RuntimeError, match="driver"):
        session.run(None, {})
    cpu.run.assert_called_once()


def test_disable_calibration(sessions, monkeypatch):
    monkeypatch.setenv("RAPID_DOC_CALIBRATION", "0")
    assert rt.create_model_session(b"model", device="auto") is sessions[0]


@pytest.mark.parametrize("gpu_ms,expected_runs", [(4, 4), (50, 2), (90, 4), (135, 2)])
def test_adaptive_sampling(sessions, monkeypatch, gpu_ms, expected_runs):
    gpu, cpu = sessions
    ticks = iter([0, .1, 0, gpu_ms / 1000] * 3)
    monkeypatch.setattr(cal, "time", Mock(perf_counter=lambda: next(ticks), time=cal.time.time))
    model = rt.create_model_session(b"adaptive", device="auto")
    model.run(None, {})
    assert cpu.run.call_count == gpu.run.call_count == expected_runs


def test_invalid_or_expired_cache(tmp_path, monkeypatch):
    path = tmp_path / "sample.json"
    path.write_text("{")
    assert cal._read(path) is None
    cal._write(path, {"decision": "gpu"})
    assert cal._read(path) == "gpu"
    monkeypatch.setattr(cal, "MAX_AGE", 0)
    assert cal._read(path) is None


@pytest.mark.parametrize("provider", [rt.DML, rt.WEBGPU])
@pytest.mark.parametrize("cached", [True, False])
def test_rejected_directml_session_lives_until_model_closes(tmp_path, provider, cached):
    gpu, cpu = Mock(), Mock()
    gpu.get_providers.return_value = [provider, rt.CPU]
    gpu.run.return_value = [np.array([1])]
    cpu.run.return_value = [np.array([2])]
    original = ref(gpu)
    path = tmp_path / "decision.json"
    model = cal._CalibratingSession(gpu, lambda: cpu, path, "test")
    del gpu
    if cached:
        cal._write(path, {"decision": "cpu"})
    assert model.run(None, {}) is cpu.run.return_value
    gc.collect()
    assert (original() is not None) == (provider == rt.DML)
    del model
    gc.collect()
    assert original() is None


def test_layout_calibration_compares_decoded_pages(sessions, monkeypatch):
    from rapid_doc.model.layout.rapid_layout_self.model_handler.pp_doclayout.v4 import LayoutCalibration

    gpu, cpu = sessions
    cpu.get_modelmeta.return_value.custom_metadata_map = {"character": "text\nfigure"}
    feed = {"im_shape": np.array([[800, 800]]), "scale_factor": np.array([[2., 2.]])}
    rows = np.array([[0, .9, 10, 10, 50, 10, 50, 50, 10, 50],
                     [1, .8, 80, 80, 95, 80, 95, 95, 80, 95]], dtype=np.float32)
    ref = [rows, np.array([2]), np.array([[0, 1]]), np.zeros((1, 2, 2)),
           np.zeros((1, 2, 2)), np.zeros((1, 5))]
    candidate = [x.copy() for x in ref]
    candidate[3][0, 0, 0] = .01  # Unused diagonal, outside the raw output tolerance.
    check = LayoutCalibration(.3, "auto")
    assert not cal._agree(ref, candidate)
    assert check(cpu, feed, ref, candidate)
    for tensor, index, value in [
        (0, (0, 0), 1), (0, (0, 1), .7), (0, (0, 2), 8),
        (0, (0, 2), 10.25), (4, (0, 1, 0), 1), (3, (0, 0, 0), np.nan),
    ]:
        changed = [x.copy() for x in candidate]
        changed[tensor][index] = value
        assert not check(cpu, feed, ref, changed)
    candidate[5][0, :2] = [90, .99]
    assert not check(cpu, feed, ref, candidate)
    candidate[5].fill(0)
    cpu.run.return_value, gpu.run.return_value = ref, candidate
    monkeypatch.setattr(cal, "_measure", Mock(side_effect=[10, 4] * 2))
    model = rt.create_model_session(b"layout", device="auto", calibration_check=check)
    # A blank first page should not lock the whole model to CPU.
    rows[:, 1] = candidate[0][:, 1] = 0
    assert model.run(None, feed) is ref
    cal._measure.assert_not_called()
    rows[:, 1] = candidate[0][:, 1] = [.9, .8]
    assert model.run(None, feed) is candidate
    rt.ort.InferenceSession.assert_called_once()
    assert rt.create_model_session(b"layout", device="auto", calibration_check=check) is gpu
    for other in (None, LayoutCalibration(.7, "auto"), LayoutCalibration(.3, "rect")):
        assert rt.create_model_session(b"layout", device="auto", calibration_check=other) is not gpu
