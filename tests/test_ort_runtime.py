from pathlib import Path
from unittest.mock import Mock

import pytest
from packaging.requirements import Requirement

from rapid_doc.backend import ort_runtime as rt

try:
    import tomllib
except ImportError:
    import tomli as tomllib


@pytest.mark.parametrize("system, machine, version, expected", [
    ("win32", "AMD64", "3.11", {"onnxruntime-directml"}),
    ("win32", "x86_64", "3.12", {"onnxruntime-directml"}),
    ("win32", "amd64", "3.10", {"onnxruntime"}),
    ("win32", "ARM64", "3.12", {"onnxruntime", "onnxruntime-ep-webgpu"}),
    ("linux", "x86_64", "3.11", {"onnxruntime", "onnxruntime-ep-webgpu"}),
    ("linux", "aarch64", "3.12", {"onnxruntime", "onnxruntime-ep-webgpu"}),
    ("linux", "aarch64", "3.10", {"onnxruntime"}),
    ("darwin", "arm64", "3.13", {"onnxruntime", "onnxruntime-ep-webgpu"}),
    ("darwin", "x86_64", "3.12", {"onnxruntime"}),
    ("linux", "riscv64", "3.12", {"onnxruntime"}),
])
def test_auto_extra(system, machine, version, expected):
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text("utf-8"))["project"]
    env = {"sys_platform": system, "platform_machine": machine, "python_version": version}
    requirements = [r for r in map(Requirement, project["optional-dependencies"]["auto"]) if r.marker.evaluate(env)]
    assert {r.name for r in requirements} == expected
    if "onnxruntime-ep-webgpu" in expected:
        assert {str(r.specifier) for r in requirements} >= {"==1.32.0", "==0.6.0"}


def test_default_respects_explicit_engine_flags(monkeypatch):
    monkeypatch.delenv("RAPID_DOC_DEVICE_MODE", raising=False)
    monkeypatch.delenv("MINERU_DEVICE_MODE", raising=False)
    assert rt.requested_device({}) == "auto"
    assert rt.requested_device({"use_cuda": True}) == "cuda"
    assert rt.requested_device({"use_dml": True}) == "dml"
    assert rt.requested_device({"use_cann": True}) == "npu"


@pytest.mark.parametrize("mode", [None, "auto"])
def test_auto_rebuilds_options_for_cpu(monkeypatch, mode):
    monkeypatch.delenv("MINERU_DEVICE_MODE", raising=False)
    if mode is None:
        monkeypatch.delenv("RAPID_DOC_DEVICE_MODE", raising=False)
    else:
        monkeypatch.setenv("RAPID_DOC_DEVICE_MODE", mode)
    monkeypatch.setattr(rt.ort, "get_available_providers", lambda: [rt.DML, rt.CPU])
    gpu = Mock(side_effect=RuntimeError("driver unavailable"))
    cpu = Mock()
    monkeypatch.setattr(rt, "_SerializedSession", gpu)
    monkeypatch.setattr(rt.ort, "InferenceSession", cpu)
    assert rt.create_model_session("model") is cpu.return_value
    assert gpu.call_args.args[1] is not cpu.call_args.kwargs["sess_options"]
    assert cpu.call_args.kwargs["sess_options"].get_session_config_entry("session.intra_op.allow_spinning") == "0"
    with pytest.raises(RuntimeError):
        gpu.call_args.args[1].get_session_config_entry("session.intra_op.allow_spinning")
    assert cpu.call_args.kwargs["providers"] == [(rt.CPU, {})]
    with pytest.raises(RuntimeError, match="driver unavailable"):
        rt.create_model_session("model", device="dml:2")
    assert gpu.call_args.args[2][0] == (rt.DML, {"device_id": 2})
    cpu.assert_called_once()


@pytest.mark.parametrize("enabled", [True, False])
def test_cpu_spinning_override(monkeypatch, enabled):
    cpu = Mock()
    monkeypatch.setattr(rt.ort, "InferenceSession", cpu)
    rt.create_model_session("model", cfg={"cpu_spinning": enabled}, device="cpu")
    options = cpu.call_args.kwargs["sess_options"]
    for scope in ("intra_op", "inter_op"):
        assert options.get_session_config_entry(f"session.{scope}.allow_spinning") == str(int(enabled))


def test_auto_detects_silent_cuda_fallback(monkeypatch):
    monkeypatch.setattr(rt.ort, "get_available_providers", lambda: [rt.CUDA, rt.DML, rt.CPU])
    cuda, cpu = Mock(), Mock()
    cuda.return_value.get_providers.return_value = [rt.CPU]
    monkeypatch.setattr(rt.ort, "InferenceSession", cpu)
    assert rt.create_model_session("model", device="auto", cuda_factory=cuda) is cpu.return_value
    with pytest.raises(RuntimeError, match=rt.CUDA):
        rt.create_model_session("model", device="cuda:1", cuda_factory=cuda)
    assert cuda.call_args.args[1][0] == (rt.CUDA, {"device_id": 1})
    cpu.assert_called_once()


def test_auto_webgpu_discovery_and_cpu_override(monkeypatch):
    monkeypatch.setattr(rt.ort, "get_available_providers", lambda: [rt.CPU])
    monkeypatch.setattr(rt.importlib.util, "find_spec", lambda name: object())
    assert rt.auto_device() == "webgpu"
    monkeypatch.setenv("RAPID_DOC_DEVICE_MODE", "cpu")
    assert rt.requested_device({"use_cuda": True}) == "cpu"
    monkeypatch.setenv("RAPID_DOC_DEVICE_MODE", "dml:-1")
    with pytest.raises(ValueError, match="device mode"):
        rt.requested_device({})


def test_model_cache_isolated_by_requested_device(monkeypatch):
    from rapid_doc.backend.pipeline import model_init

    cache = model_init.AtomModelSingleton()
    monkeypatch.setattr(cache, "_models", {})
    monkeypatch.setattr(model_init, "atom_model_init", lambda **kwargs: object())
    monkeypatch.setenv("RAPID_DOC_DEVICE_MODE", "cpu")
    first = cache.get_atom_model(model_init.AtomicModel.Layout)
    monkeypatch.setenv("RAPID_DOC_DEVICE_MODE", "auto")
    assert cache.get_atom_model(model_init.AtomicModel.Layout) is not first
    monkeypatch.setenv("RAPID_DOC_DEVICE_MODE", "cpu")
    assert cache.get_atom_model(model_init.AtomicModel.Layout) is first

def test_formula_partition_preserves_capture_and_metadata(tmp_path):
    import numpy as np
    import onnx
    from onnx import TensorProto as T, helper as h
    from rapid_doc.model.formula.rapid_formula_self.inference_engine.onnxruntime.partition import partition_formula

    def vector(name):
        return h.make_tensor_value_info(name, T.FLOAT, [1, 2])

    body = h.make_graph([
        h.make_node("Identity", ["cond"], ["next_cond"]),
        h.make_node("Add", ["state", "features"], ["next_state"]),
    ], "body", [h.make_tensor_value_info("i", T.INT64, []),
                h.make_tensor_value_info("cond", T.BOOL, []), vector("state")],
        [h.make_tensor_value_info("next_cond", T.BOOL, []), vector("next_state")])
    graph = h.make_graph([
        h.make_node("Transpose", ["x"], ["features"], perm=[1, 0]),
        h.make_node("Loop", ["count", "start", "features"], ["result"], body=body),
    ], "formula", [h.make_tensor_value_info("x", T.FLOAT, [2, 1])], [vector("result")],
        initializer=[h.make_tensor("count", T.INT64, [], [2]), h.make_tensor("start", T.BOOL, [], [True])],
        value_info=[vector("features")])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    h.set_model_props(model, {"character": "dictionary"})
    path = tmp_path / "formula.onnx"
    onnx.save(model, path)
    encoder, decoder = partition_formula(path)
    inputs = {"x": np.array([[1], [2]], dtype=np.float32)}
    original = rt.create_model_session(path, device="cpu")
    first = rt.create_model_session(encoder, device="cpu")
    second = rt.create_model_session(decoder, device="cpu")
    assert first.get_modelmeta().custom_metadata_map["character"] == "dictionary"
    actual = second.run(None, {"features": first.run(None, inputs)[0]})[0]
    np.testing.assert_array_equal(actual, original.run(None, inputs)[0])


@pytest.mark.parametrize("device", ["auto", "dml", "directml:0", "webgpu"])
def test_formula_acceleration_keeps_loop_on_cpu(device, monkeypatch, tmp_path):
    import numpy as np
    from rapid_doc.model.formula.rapid_formula_self.inference_engine.onnxruntime import main, partition
    from rapid_doc.model.formula.rapid_formula_self.utils.typings import RapidFormulaInput

    path = tmp_path / "formula.onnx"
    path.touch()
    monkeypatch.setenv("RAPID_DOC_DEVICE_MODE", device)
    monkeypatch.setattr(main, "auto_device", lambda: "dml")
    monkeypatch.setattr(partition, "partition_formula", lambda _: (b"encoder", b"decoder"))
    encoder, decoder = Mock(), Mock()
    encoder.get_inputs.return_value = [Mock()]
    decoder.get_inputs.return_value = [Mock()]
    decoder.get_inputs.return_value[0].name = "features"
    encoder.run.return_value = ["encoded"]
    sessions = {b"encoder": encoder, b"decoder": decoder}
    opened = {}

    def create(model, *, cfg, device):
        opened[model] = device
        return sessions[model]

    monkeypatch.setattr(main, "create_model_session", create)
    engine = main.OrtInferSession(RapidFormulaInput(model_dir_or_path=path))
    assert opened == {b"encoder": device, b"decoder": "cpu"}
    assert engine(np.ones((1, 1))) is decoder.run.return_value
    decoder.run.assert_called_once_with(None, {"features": "encoded"})


@pytest.mark.parametrize("requested, fallback", [("auto", "cpu"), ("dml", "dml"), ("webgpu", None)])
def test_formula_split_failure_respects_device(requested, fallback, monkeypatch, tmp_path):
    from rapid_doc.model.formula.rapid_formula_self.inference_engine.onnxruntime import main, partition
    from rapid_doc.model.formula.rapid_formula_self.utils.typings import RapidFormulaInput

    path = tmp_path / "custom.onnx"
    path.touch()
    monkeypatch.setenv("RAPID_DOC_DEVICE_MODE", requested)
    monkeypatch.setattr(main, "auto_device", lambda: "webgpu")
    monkeypatch.setattr(partition, "partition_formula", Mock(side_effect=ValueError("unknown graph")))
    create = Mock()
    monkeypatch.setattr(main, "create_model_session", create)
    cfg = RapidFormulaInput(model_dir_or_path=path)
    if fallback is None:
        with pytest.raises(ValueError, match="unknown graph"):
            main.OrtInferSession(cfg)
        create.assert_not_called()
    else:
        engine = main.OrtInferSession(cfg)
        assert engine.decoder_session is None
        create.assert_called_once()
        assert create.call_args.args == (path,)
        assert create.call_args.kwargs["device"] == fallback


@pytest.mark.parametrize("devices,expected", [
    (["NPU"], "cpu"),
    (["NPU", "CPU"], "openvino:cpu"),
    (["CPU", "GPU"], "openvino:gpu"),
])
def test_auto_openvino_devices(monkeypatch, devices, expected):
    from types import SimpleNamespace

    monkeypatch.setattr(rt.ort, "get_available_providers", lambda: [rt.CPU])
    monkeypatch.setattr(rt.importlib.util, "find_spec", lambda name: object() if name.endswith("openvino") else None)
    monkeypatch.setattr(rt.ort, "OrtHardwareDeviceType", SimpleNamespace(GPU="GPU", CPU="CPU"), raising=False)
    eps = [SimpleNamespace(device=SimpleNamespace(type=d)) for d in devices]
    monkeypatch.setattr(rt, "_openvino_devices", lambda: ("OpenVINOExecutionProvider", eps))
    assert rt.auto_device() == expected
