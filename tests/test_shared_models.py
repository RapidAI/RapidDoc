import hashlib
import json
import logging
from unittest.mock import MagicMock

import numpy as np
import pytest
import requests
from PIL import Image

from rapid_doc.model.formula.rapid_formula_self.main import LoadImage as FormulaImage
from rapid_doc.model.layout.rapid_layout_self.main import LoadImage as LayoutImage
from rapid_doc.model.table.rapid_table_self.utils.download_file import (
    DownloadFile,
    DownloadFileException,
    DownloadFileInput,
)
from rapid_doc.model.table.rapid_table_self.utils.load_image import (
    LoadImage as TableImage,
)
from scripts.sync_model_catalog import CATALOG, projections, sync


def test_shared_model_catalog():
    sync()
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    models = catalog["models"]
    hashes = set()
    for _, config in projections(catalog):
        for entry in config.get("onnxruntime", config).values():
            checksum = entry["SHA256"]
            hashes.update(
                checksum.values() if isinstance(checksum, dict) else [checksum]
            )
    for model_id, model in models.items():
        assert model["sha256"] in hashes, model_id


def test_cpu_memory_query_does_not_import_torch(monkeypatch):
    from rapid_doc.utils import model_utils

    load = MagicMock()
    monkeypatch.setattr(model_utils, "import_package", load)
    assert model_utils.get_vram("cpu") is None
    load.assert_not_called()


@pytest.mark.parametrize("device,flag", [("cuda:2", "cuda"), ("npu:2", "cann")])
def test_ocr_without_ops_stays_on_onnx(monkeypatch, device, flag):
    from rapid_doc.model.ocr import rapid_ocr

    factory = MagicMock()
    monkeypatch.setattr(rapid_ocr, "get_device", lambda: device)
    monkeypatch.setattr(rapid_ocr, "RapidOCR", factory)
    monkeypatch.setattr(rapid_ocr, "install_onnx_ops", lambda *_: {})
    monkeypatch.setattr(
        "rapid_doc.model.ocr.gpu_session.install_gpu_sessions", MagicMock()
    )
    rapid_ocr.RapidOcrModel(ocr_config={"onnx_ops": False})
    params = factory.call_args.kwargs["params"]
    for task in ("Det", "Rec"):
        assert params[f"{task}.engine_type"].value == "onnxruntime"
        assert params[f"{task}.model_path"].endswith(".onnx")
    assert params[f"EngineConfig.onnxruntime.{flag}_ep_cfg.device_id"] == 2


def test_removed_engines_are_rejected():
    from rapid_doc.model.formula.rapid_formula_self import EngineType as FormulaEngine
    from rapid_doc.model.ocr.rapid_ocr import RapidOcrModel
    from rapid_doc.model.table.rapid_table_self import (
        EngineType,
        ModelType,
        RapidTable,
        RapidTableInput,
    )

    for engine in (EngineType, FormulaEngine):
        assert {item.value for item in engine} == {"onnxruntime", "openvino"}
    for name in ("unitable", "unet_unitable", "q_cls", "paddle_q_cls", "ppstructure_en", "ppstructure_zh"):
        with pytest.raises(ValueError):
            ModelType(name)
        with pytest.raises(ValueError):
            RapidTable(RapidTableInput(model_type=name))
    with pytest.raises(ValueError):
        RapidOcrModel(ocr_config={"engine_type": "torch"})


@pytest.mark.parametrize(
    "loader,expected",
    [
        (LayoutImage, [12, 34, 56]),
        (FormulaImage, [12, 34, 56]),
        (TableImage, [56, 34, 12]),
    ],
)
def test_model_input_channels(loader, expected, tmp_path):
    image = Image.new("RGB", (2, 2), (12, 34, 56))
    path = tmp_path / "image.png"
    image.save(path)
    load = loader()
    for source in (image, path, path.read_bytes()):
        assert load(source)[0, 0].tolist() == expected
    pixels = np.asarray(image)
    np.testing.assert_array_equal(load(pixels), pixels)


def test_table_download_retry_and_atomic_publish(tmp_path, monkeypatch):
    path = tmp_path / "weights.onnx"
    path.write_bytes(b"old")
    req = DownloadFileInput(
        "https://example.invalid/weights",
        path,
        logging.getLogger(),
        hashlib.sha256(b"good").hexdigest(),
    )
    response = MagicMock()
    response.__enter__.return_value = response
    response.headers = {}
    response.iter_content.side_effect = [
        requests.ConnectionError(),
        [b"bad"],
        [b"good"],
    ]
    monkeypatch.setattr(requests, "get", MagicMock(return_value=response))
    monkeypatch.setattr(DownloadFile, "RETRY_INTERVAL", 0)
    with pytest.raises(DownloadFileException, match="SHA-256"):
        DownloadFile.run(req)
    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]
    DownloadFile.run(req)
    assert path.read_bytes() == b"good"


def test_catalog_can_rebuild_missing_files(tmp_path, monkeypatch):
    from scripts import sync_model_catalog as registry

    monkeypatch.setattr(registry, "PACKAGE", tmp_path)
    with pytest.raises(ValueError, match="stale"):
        sync()
    sync(check=False)
    sync()
    path = tmp_path / "model" / registry.OUTPUT
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="stale"):
        sync()
    sync(check=False)
    sync()


@pytest.mark.parametrize("kind", ["layout", "formula", "table"])
@pytest.mark.parametrize("backend", ["onnxruntime", "openvino"])
def test_shared_sessions_execute_real_graph(kind, backend, tmp_path, monkeypatch):
    from importlib import import_module
    from types import SimpleNamespace

    import onnx
    from onnx import TensorProto, helper

    from rapid_doc.model.common.session import EngineType

    if backend == "openvino":
        pytest.importorskip("onnxruntime_ep_openvino")
    monkeypatch.setenv("RAPID_DOC_DEVICE_MODE", "cpu")
    package = f"rapid_doc.model.{kind}.rapid_{kind}_self"
    base = import_module(package + ".inference_engine.base")
    assert import_module(package + ".utils.typings").EngineType is EngineType
    tensors = [
        helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 2])
        for name in ("x", "y")
    ]
    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])], "test", tensors[:1], tensors[1:]
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8
    )
    metadata = '{"tokens": [1, 2]}' if kind == "formula" else "a\nb"
    helper.set_model_props(model, {"character": metadata})
    path = tmp_path / "identity.onnx"
    onnx.save(model, path)
    cfg = dict(
        model_dir_or_path=path,
        engine_type=EngineType(backend),
        engine_cfg={},
        model_type=None,
    )
    session = base.get_engine(cfg["engine_type"])(
        cfg if kind == "table" else SimpleNamespace(**cfg)
    )
    if backend == "openvino":
        assert "OpenVINOExecutionProvider" in session.session.get_providers()
    x = np.array([[0.2, 1]], dtype=np.float32)
    np.testing.assert_array_equal(session(x)[0], x)
    assert session.have_key()
    assert session.characters == (
        {"tokens": [1, 2]} if kind == "formula" else ["a", "b"]
    )
