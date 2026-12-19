from pathlib import Path
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from rapid_doc.model.common.session import engine_config


@pytest.mark.parametrize("task", ["layout", "formula", "table", "ocr", "orientation"])
def test_shared_engine_defaults(task):
    cfg = engine_config(task)
    assert not cfg.use_cuda
    assert cfg.cpu_ep_cfg.arena_extend_strategy == "kSameAsRequested"
    assert cfg.cuda_ep_cfg.device_id == 0
    assert cfg.cuda_ep_cfg.cudnn_conv_algo_search == "EXHAUSTIVE"
    assert cfg.cuda_ep_cfg.do_copy_in_default_stream
    assert "gpu_mem_limit" not in cfg.cuda_ep_cfg
    if task == "orientation":
        assert cfg.cann_ep_cfg is None
    else:
        assert "npu_mem_limit" not in cfg.cann_ep_cfg
        assert cfg.cann_ep_cfg.enable_cann_graph
    assert "dm_ep_cfg" not in cfg and cfg.dml_ep_cfg is None
    threads = (4, 1) if task == "table" else (-1, -1)
    assert (cfg.intra_op_num_threads, cfg.inter_op_num_threads) == threads
    assert not cfg.enable_cpu_mem_arena
    assert ("coreml_ep_cfg" in cfg) == (task == "ocr")


def test_engine_override_isolation():
    cfg = engine_config(
        "layout",
        {
            "cuda_ep_cfg": {"device_id": 3},
            "cuda_ep_cfg.gpu_mem_limit": 8192,
            "dm_ep_cfg.device_id": 2,
            "mask_uint8": False,
        },
    )
    assert not cfg.mask_uint8 and cfg.io_binding
    assert cfg.cuda_ep_cfg.device_id == 3 and cfg.cuda_ep_cfg.gpu_mem_limit == 8192
    assert cfg.cuda_ep_cfg.cudnn_conv_algo_search == "EXHAUSTIVE"
    assert cfg.dml_ep_cfg.device_id == 2
    cfg.cuda_ep_cfg.device_id = 9
    assert engine_config("layout").mask_uint8
    assert engine_config("layout").cuda_ep_cfg.device_id == 0
    assert (
        engine_config("formula").onnx_ops and engine_config("formula").onnx_ops_fallback
    )
    table = engine_config("table")
    assert (
        table.unet_conv_cache
        and table.slanet_partition
        and table.cls_output_type == "auto"
    )


def test_ocr_custom_config_and_params(tmp_path):
    from rapid_doc.model.ocr.runtime.main import DEFAULT_CFG_PATH, RapidOCR

    file = tmp_path / "ocr.yaml"
    custom = OmegaConf.load(DEFAULT_CFG_PATH)
    assert "EngineConfig" not in custom
    custom.EngineConfig = {
        "onnxruntime": {"intra_op_num_threads": 2, "cuda_ep_cfg": {"device_id": 1}}
    }
    OmegaConf.save(custom, file)
    engine = RapidOCR(
        config_path=str(file),
        params={
            "EngineConfig.onnxruntime.intra_op_num_threads": 3,
            "EngineConfig.onnxruntime.dm_ep_cfg.device_id": 4,
        },
    )
    cfg = engine.cfg.EngineConfig.onnxruntime
    assert cfg.intra_op_num_threads == 3 and cfg.cuda_ep_cfg.device_id == 1
    assert cfg.dml_ep_cfg.device_id == 4
    assert "gpu_mem_limit" not in cfg.cuda_ep_cfg
    assert RapidOCR().cfg.EngineConfig.onnxruntime.intra_op_num_threads == -1


def test_orientation_provider_overrides(monkeypatch, tmp_path):
    from rapid_doc.model.orientation.rapid_orientation import utils

    path = tmp_path / "orientation.onnx"
    path.touch()
    create = Mock()
    monkeypatch.setattr(utils, "create_model_session", create)
    utils.OrtInferSession(
        {
            "model_path": path,
            "use_cuda": True,
            "CUDAExecutionProvider": {"device_id": 1},
            "engine_cfg": {"cuda_ep_cfg.device_id": 2},
        }
    )
    cfg = create.call_args.args[2]
    assert cfg.use_cuda and cfg.cuda_ep_cfg.device_id == 2
    assert "gpu_mem_limit" not in cfg.cuda_ep_cfg


def test_table_classifier_respects_output_override(monkeypatch):
    from rapid_doc.model.table.rapid_table_self.table_cls import main

    monkeypatch.setattr(main, "get_engine", Mock(return_value=Mock()))
    cfg = {
        "engine_type": None,
        "engine_cfg": {"cls_output_type": "logits"},
        "model_dir_or_path": "paddle_cls.onnx",
    }
    assert main.PaddleCls(cfg).output_type == "logits"
    cfg["engine_cfg"] = {}
    assert main.PaddleCls(cfg).output_type == "probabilities"


def test_only_one_engine_config():
    root = Path(__file__).resolve().parents[1] / "rapid_doc" / "model"
    assert list(root.rglob("engine_cfg.yaml")) == [root / "common" / "engine_cfg.yaml"]


@pytest.mark.parametrize("task", ["layout", "formula", "table", "ocr", "orientation"])
@pytest.mark.parametrize(
    "device,provider,key,limit",
    [
        ("cuda", "CUDAExecutionProvider", "cuda_ep_cfg", "gpu_mem_limit"),
        ("npu", "CANNExecutionProvider", "cann_ep_cfg", "npu_mem_limit"),
    ],
)
def test_provider_limits_are_opt_in(monkeypatch, task, device, provider, key, limit):
    from rapid_doc.backend import ort_runtime as rt

    factory = Mock()
    factory.return_value.get_providers.return_value = [provider, rt.CPU]
    monkeypatch.setattr(rt.ort, "get_available_providers", lambda: [provider, rt.CPU])
    monkeypatch.setattr(rt.ort, "InferenceSession", factory)
    for size in (None, 8 * 1024**3, None):
        overrides = {f"{key}.{limit}": size} if size else {}
        cfg = engine_config(task, overrides)
        rt.create_model_session("example.onnx", cfg=cfg, device=device + ":2")
        ep, params = factory.call_args.kwargs["providers"][0]
        assert ep == provider and params["device_id"] == 2
        if size is None:
            assert limit not in params
        else:
            assert params[limit] == size


@pytest.mark.parametrize("custom", [None, "", "/custom/cache"])
def test_coreml_cache_is_resolved_only_for_coreml(monkeypatch, tmp_path, custom):
    from rapid_doc.backend import ort_runtime as rt
    from rapid_doc.model.ocr.runtime import RapidOCR

    provider = "CoreMLExecutionProvider"
    factory = Mock()
    factory.return_value.get_providers.return_value = [provider, rt.CPU]
    monkeypatch.setattr(rt.ort, "get_available_providers", lambda: [provider, rt.CPU])
    monkeypatch.setattr(rt.ort, "InferenceSession", factory)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("RAPID_MODELS_DIR", str(tmp_path / "weights"))
    params = {"EngineConfig.onnxruntime.use_coreml": True}
    if custom is not None:
        params["EngineConfig.onnxruntime.coreml_ep_cfg.ModelCacheDirectory"] = custom
    cfg = RapidOCR(params=params).cfg.EngineConfig.onnxruntime
    rt.create_model_session("example.onnx", cfg=cfg, device="coreml")
    ep, opts = factory.call_args.kwargs["providers"][0]
    assert ep == provider
    expected = (
        str(tmp_path / ".cache" / "rapid_doc" / "coreml") if custom is None else custom
    )
    assert opts["ModelCacheDirectory"] == expected
    assert opts["ModelFormat"] == "MLProgram"
    assert cfg.coreml_ep_cfg.get("ModelCacheDirectory") == custom
    monkeypatch.setattr(rt, "cache_root", Mock(side_effect=AssertionError))
    rt.create_model_session("example.onnx", cfg=cfg, device="cpu")
    assert not (tmp_path / ".cache").exists()
