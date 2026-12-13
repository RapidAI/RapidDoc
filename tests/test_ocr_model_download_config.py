import importlib.util
from pathlib import Path

import pytest

from rapid_doc.utils import models_download_utils


@pytest.fixture(params=['project', 'docker'])
def downloader(request, monkeypatch):
    if request.param == 'project':
        return models_download_utils
    path = Path(__file__).parents[1] / 'docker/models_download_utils.py'
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location('docker_model_download_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("device", ["cpu", "cuda:0", "auto", "npu:0", "all"])
def test_default_downloads(downloader, monkeypatch, tmp_path, device):
    monkeypatch.setenv("RAPID_MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("RAPID_DOC_DEVICE_MODE", device)
    seen = []

    def cached(path, sha256):
        assert len(sha256) == 64
        seen.append(path.relative_to(tmp_path).as_posix())
        return True

    monkeypatch.setattr(downloader.DownloadFile, "_should_skip_download", staticmethod(cached))
    assert downloader.download_pipeline_models()
    expected = {"lynxtsr/eyes_splitter.onnx", "lynxtsr/head.onnx", "pp_formulanet_plus_m.onnx"}
    if device != "npu:0":
        expected.add("pp_doclayoutv4.onnx")
    if device in ("npu:0", "all"):
        expected.add("doclayout_yolo_docstructbench_imgsz1024.onnx")
    assert set(seen) == expected


@pytest.mark.parametrize("subdir", ["", "lynxtsr"])
def test_lynxtsr_local_cache(tmp_path, monkeypatch, subdir):
    import hashlib
    from rapid_doc.model.table.rapid_table_self.model_processor.main import DownloadFile, ModelProcessor, ModelType

    directory = tmp_path / subdir
    directory.mkdir(exist_ok=True)
    hashes = {}
    for name in ("head.onnx", "eyes_splitter.onnx"):
        (directory / name).write_bytes(name.encode())
        hashes[name] = hashlib.sha256(name.encode()).hexdigest()
    monkeypatch.setattr(ModelProcessor, "DEFAULT_MODEL_DIR", tmp_path)
    monkeypatch.setattr(ModelProcessor, "model_map", {"lynxtsr": {
        "model_dir_or_path": "https://example.test/lynxtsr", "SHA256": hashes}})
    monkeypatch.setattr(DownloadFile, "run", lambda _: pytest.fail("unexpected download"))
    paths = ModelProcessor.get_model_path(ModelType.LYNXTSR)
    assert paths == {Path(n).stem: str(directory / n) for n in hashes}
