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
    expected = {"PP-OCRv6_det_small.onnx", "PP-OCRv6_rec_small.onnx",
                "rapid_orientation.onnx", "pp-ocrv4_mobile_seal_det.onnx", "lynxtsr_eyes_splitter.onnx", "lynxtsr_head.onnx", "rapid_formula_m.onnx", "rapid_formula_pdf.onnx"}
    expected.add("pp_doclayoutv4.onnx")
    assert set(seen) == expected


@pytest.mark.parametrize("subdir", ["", "lynxtsr"])
def test_lynxtsr_prefetch_reuses_verified_legacy_files(downloader, monkeypatch, tmp_path, subdir):
    import hashlib
    from types import SimpleNamespace
    from omegaconf import OmegaConf

    directory = tmp_path / subdir
    directory.mkdir(exist_ok=True)
    hashes = {}
    for old in ("eyes_splitter.onnx", "head.onnx"):
        (directory / old).write_bytes(old.encode())
        hashes["lynxtsr_" + old] = hashlib.sha256(old.encode()).hexdigest()
    config = OmegaConf.create({"lynxtsr": {"model_dir_or_path": "https://example.test/lynxtsr",
                                          "cache_subdir": ".", "SHA256": hashes}})
    monkeypatch.setattr(downloader, "read_yaml", lambda _: config)
    requested = []
    monkeypatch.setattr(downloader.DownloadFile, "run", lambda request: requested.append(request.save_path))
    package = SimpleNamespace(__file__=__file__)
    downloader.default_download(tmp_path, None, package)
    assert requested == []
    (directory / "head.onnx").write_bytes(b"unrelated")
    downloader.default_download(tmp_path, None, package)
    assert requested == [tmp_path / "lynxtsr_head.onnx"]


@pytest.mark.parametrize("subdir,prefix", [("", "lynxtsr_"), ("", ""), ("lynxtsr", "")])
def test_lynxtsr_local_cache(tmp_path, monkeypatch, subdir, prefix):
    import hashlib
    from rapid_doc.model.table.rapid_table_self.model_processor.main import DownloadFile, ModelProcessor, ModelType

    directory = tmp_path / subdir
    directory.mkdir(exist_ok=True)
    hashes = {}
    for name in ("head.onnx", "eyes_splitter.onnx"):
        (directory / (prefix + name)).write_bytes(name.encode())
        hashes["lynxtsr_" + name] = hashlib.sha256(name.encode()).hexdigest()
    monkeypatch.setattr(ModelProcessor, "DEFAULT_MODEL_DIR", tmp_path)
    monkeypatch.setattr(ModelProcessor, "model_map", {"lynxtsr": {
        "model_dir_or_path": "https://example.test/lynxtsr", "cache_subdir": ".", "SHA256": hashes}})
    monkeypatch.setattr(DownloadFile, "run", lambda _: pytest.fail("unexpected download"))
    paths = ModelProcessor.get_model_path(ModelType.LYNXTSR)
    assert paths == {key: str(directory / f"{prefix}{key}.onnx") for key in ("head", "eyes_splitter")}
