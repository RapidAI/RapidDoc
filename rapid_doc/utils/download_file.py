"""Offline prefetch selection, sharing verification and publication with lazy downloads."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from rapid_doc.model.common.download import (
    DownloadFile as ModelDownload,
    DownloadFileInput as ModelRequest,
    DownloadFileException as DownloadFileException,
    requests as requests,
)
from rapid_doc.model.common.registry import defaults
from rapid_doc.model.common.utils import get_file_sha256 as get_file_sha256
from rapid_doc.utils.device_env import DEFAULT_DEVICE, device_from_env

logger = logging.getLogger(__name__)


@dataclass
class DownloadFileInput:
    file_url: str
    save_path: Union[str, Path]
    sha256: Optional[str] = None


SHARED_MODELS = [
    *(Path(entry["model_dir_or_path"]).name for entry in defaults().values()),
    "rapid_formula_m.onnx",
    "rapid_formula_pdf.onnx",
    "lynxtsr/lynxtsr_eyes_splitter.onnx",
    "lynxtsr/lynxtsr_head.onnx",
]
CPU_MODEL = ["pp_doclayoutv4.onnx", *SHARED_MODELS]
GPU_MODEL = CPU_MODEL


class DownloadFile(ModelDownload):
    @classmethod
    def run(cls, input_params: DownloadFileInput):
        device_mode = device_from_env() or DEFAULT_DEVICE
        if device_mode.startswith("cuda"):
            default_model = GPU_MODEL
        elif device_mode == "all":
            default_model = set(CPU_MODEL + GPU_MODEL)
        else:
            default_model = CPU_MODEL
        if not any(k in input_params.file_url for k in default_model):
            return

        save_path = Path(input_params.save_path)

        cls._ensure_parent_dir_exists(save_path)
        if cls._should_skip_download(save_path, input_params.sha256):
            return

        cls._publish(
            ModelRequest(input_params.file_url, save_path, logger, input_params.sha256)
        )

    @classmethod
    def _should_skip_download(cls, path, expected_sha256):
        return super()._should_skip_download(path, expected_sha256, logger)
