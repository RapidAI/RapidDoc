import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from rapid_doc.backend import ort_runtime as gpu_session
from rapid_doc.model.ocr import rapid_ocr
from rapid_doc.model.ocr.gpu_session import install_gpu_sessions


@pytest.fixture
def engine():
    cfg = OmegaConf.create({
        name: {"engine_type": "onnxruntime", "model_path": name + ".onnx", "session": None}
        for name in ("Det", "Rec")
    })
    return SimpleNamespace(cfg=cfg, text_det=Mock(), text_rec=Mock(rec_batch_num=6))


def test_directml_options_and_custom_session(monkeypatch, engine):
    engine.cfg.Rec.session = "user"
    original = engine.text_rec.session.session
    options = engine.text_det.session.session.get_session_options.return_value
    factory = Mock()
    dml = "DmlExecutionProvider"
    factory.return_value.get_providers.return_value = [dml, "CPUExecutionProvider"]
    monkeypatch.setattr(gpu_session.ort, "get_available_providers", lambda: [dml])
    monkeypatch.setattr(gpu_session, "_SerializedSession", factory)
    install_gpu_sessions(engine, "dml")
    assert factory.call_count == 1
    assert factory.call_args.args[:3] == ("Det.onnx", options, [dml, "CPUExecutionProvider"])
    assert options.enable_mem_pattern is False
    assert options.execution_mode == gpu_session.ort.ExecutionMode.ORT_SEQUENTIAL
    assert engine.text_rec.session.session is original


@pytest.mark.parametrize("device,enabled,wide_cpu", [
    ("auto", "1", True), ("auto", "0", False), ("dml", "1", False),
])
def test_wide_recognition_avoids_dynamic_dml_compilation(monkeypatch, engine, device, enabled, wide_cpu):
    from rapid_doc.model.ocr import gpu_session as installer

    monkeypatch.setenv("RAPID_DOC_CALIBRATION", enabled)
    monkeypatch.setattr(installer, "auto_device", lambda: "dml")
    monkeypatch.setattr(installer, "create_model_session", Mock(side_effect=[Mock(), Mock()]))
    engine.text_rec.rec_image_shape = (3, 48, 384)
    original = engine.text_rec.session.session
    install_gpu_sessions(engine, device)
    session = engine.text_rec.session.session
    for width in [384, 650, 384]:
        session.run(None, {"x": SimpleNamespace(shape=(1, 3, 48, width))})
    assert original.run.call_count == int(wide_cpu)


def test_webgpu_registers_once_and_rejects_cpu_fallback(monkeypatch, engine):
    plugin = Mock()
    monkeypatch.setitem(sys.modules, "onnxruntime_ep_webgpu", plugin)
    monkeypatch.setattr(gpu_session, "_registered_pid", None)
    ort = Mock()
    monkeypatch.setattr(gpu_session, "ort", ort)
    ep = SimpleNamespace(ep_name="WebGpuExecutionProvider",
                         device=SimpleNamespace(type=ort.OrtHardwareDeviceType.GPU, vendor_id=0x8086))
    ort.get_ep_devices.return_value = [ep]
    factory = Mock()
    detector, recognizer = Mock(), Mock()
    detector.get_providers.return_value = [ep.ep_name]
    recognizer.get_providers.return_value = ["CPUExecutionProvider"]
    factory.side_effect = [detector, recognizer]
    monkeypatch.setattr(gpu_session, "_SerializedSession", factory)
    with pytest.raises(RuntimeError, match="WebGpuExecutionProvider for Rec"):
        install_gpu_sessions(engine, "webgpu")
    ort.register_execution_provider_library.assert_called_once()
    assert factory.call_count == 2


@pytest.mark.parametrize("explicit", [True, False])
def test_missing_plugin_only_skipped_for_implicit_cuda(monkeypatch, engine, explicit):
    from rapid_doc.backend.onnx_ops import native

    monkeypatch.delenv("ONNXRUNTIME_OPS_LIBRARY", raising=False)
    monkeypatch.setattr(native, "library_path", Mock(side_effect=FileNotFoundError))
    monkeypatch.setattr(rapid_ocr, "get_device", lambda: "cuda")
    for adapter in (engine.text_det, engine.text_rec):
        adapter.session.session.get_providers.return_value = ["CUDAExecutionProvider"]
    constructor = Mock(return_value=engine)
    monkeypatch.setattr(rapid_ocr, "RapidOCR", constructor)
    install = Mock(return_value={})
    monkeypatch.setattr(rapid_ocr, "install_onnx_ops", install)
    rapid_ocr.RapidOcrModel(ocr_config={"onnx_ops": True} if explicit else {})
    assert constructor.call_args.kwargs["params"]["EngineConfig.onnxruntime.use_cuda"]
    assert (install.call_args.args[1] is not None) == explicit


def test_auto_cuda_preserves_explicit_limit(monkeypatch, engine):
    from rapid_doc.model.ocr import gpu_session as installer

    factory = Mock()
    monkeypatch.setattr(installer, "auto_device", lambda: "cuda")
    monkeypatch.setattr(installer, "create_model_session", factory)
    engine.cfg.Det.engine_cfg = {"cuda_ep_cfg": {"gpu_mem_limit": 1024**3}}
    engine.cfg.Rec.engine_cfg = {"use_coreml": True}
    original = engine.text_rec.session.session
    original.get_providers.return_value = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    install_gpu_sessions(engine, "auto")
    assert factory.call_count == 1
    assert factory.call_args.kwargs["cfg"]["cuda_ep_cfg"]["gpu_mem_limit"] == 1024**3
    assert engine.text_rec.session.session is original
