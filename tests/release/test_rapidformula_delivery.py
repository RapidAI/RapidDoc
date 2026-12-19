import hashlib
import logging
from unittest.mock import MagicMock
from zipfile import ZipFile

import pytest

from scripts.release.build_rapidformula_cuda import verify_bundle


@pytest.mark.parametrize("kind", ["model", "prefetch", "docker"])
def test_download_publishes_only_verified_content(tmp_path, monkeypatch, kind):
    if kind == "model":
        from rapid_doc.model.formula.rapid_formula_self.utils import download_file as module
    elif kind == "prefetch":
        from rapid_doc.utils import download_file as module
    else:
        import importlib.util
        from pathlib import Path

        spec = importlib.util.spec_from_file_location(
            "docker_download", Path(__file__).parents[2] / "docker/download_file.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    target = tmp_path / "rapid_formula_m.onnx"
    target.write_bytes(b"old")
    req = module.DownloadFileInput(
        file_url="https://example.invalid/rapid_formula_m.onnx",
        save_path=target,
        sha256=hashlib.sha256(b"good").hexdigest(),
        **({"logger": logging.getLogger(__name__)} if kind == "model" else {}),
    )
    response = MagicMock()
    response.__enter__.return_value = response
    response.headers = {}
    response.iter_content.side_effect = [[b"bad"], OSError("disconnect"), [b"go", b"od"]]
    get = MagicMock(return_value=response)
    monkeypatch.setattr(module.requests, "get", get)
    for error in (module.DownloadFileException, OSError):
        with pytest.raises(error):
            module.DownloadFile.run(req)
        assert target.read_bytes() == b"old"
        assert list(tmp_path.iterdir()) == [target]
    module.DownloadFile.run(req)
    module.DownloadFile.run(req)
    assert get.call_count == 3
    assert target.read_bytes() == b"good"


@pytest.mark.parametrize("windows", [True, False])
def test_cuda_bundle_rejects_pre_batch_plugin(tmp_path, windows):
    prefix = "onnx_ops/"
    operators, decoder = (("onnxruntime_ops.dll", "rapidformula_cuda.dll") if windows
                          else ("libonnxruntime_ops.so", "librapidformula_cuda.so"))
    path = tmp_path / "bundle.zip"
    data = b"MZ" if windows else b"\x7fELF"
    data += b"".join(b"rapidformula_cuda_" + name + b"_v1\0"
                     for name in (b"create", b"step", b"destroy"))
    for batch in (False, True):
        with ZipFile(path, "w") as z:
            z.writestr(prefix + operators, b"ops")
            z.writestr(prefix + decoder, data + (b"rapidformula_cuda_batch_v1\0" if batch else b""))
        if batch:
            verify_bundle(path, prefix, windows)
        else:
            with pytest.raises(ValueError, match="batch_v1"):
                verify_bundle(path, prefix, windows)
