from unittest.mock import Mock

import pytest

from rapid_doc.utils import config_reader, download_file


@pytest.mark.parametrize("current, legacy, expected", [
    ("cpu", "cuda", "cpu"),
    (" cuda:1 ", None, "cuda:1"),
    (None, "cuda:0", "cuda:0"),
    ("", "cuda", "cuda"),
    ("  ", " cuda ", "cuda"),
    (None, None, "cpu"),
    ("", " ", "cpu"),
])
def test_device_precedence(monkeypatch, current, legacy, expected):
    for key, value in (("RAPID_DOC_DEVICE_MODE", current), ("MINERU_DEVICE_MODE", legacy)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    monkeypatch.setattr(config_reader, "import_package", lambda _: None)
    assert config_reader.get_device() == expected


def test_download_reads_device_at_call_time(monkeypatch, tmp_path):
    monkeypatch.setattr(download_file, "CPU_MODEL", ["cpu.onnx"])
    monkeypatch.setattr(download_file, "GPU_MODEL", ["gpu.onnx"])
    check = Mock(return_value=True)
    monkeypatch.setattr(download_file.DownloadFile, "_should_skip_download", check)
    item = download_file.DownloadFileInput("gpu.onnx", tmp_path / "gpu.onnx")
    monkeypatch.setenv("MINERU_DEVICE_MODE", "cuda")
    monkeypatch.setenv("RAPID_DOC_DEVICE_MODE", "cpu")
    download_file.DownloadFile.run(item)
    check.assert_not_called()
    monkeypatch.delenv("RAPID_DOC_DEVICE_MODE")
    download_file.DownloadFile.run(item)
    check.assert_called_once()
