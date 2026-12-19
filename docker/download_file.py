import os
import sys
from uuid import uuid4
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import requests
from tqdm import tqdm
from loguru import logger


@dataclass
class DownloadFileInput:
    file_url: str
    save_path: Union[str, Path]
    sha256: Optional[str] = None

# OCR and orientation models ship in the wheel. Other backends are opt-in.
SHARED_MODELS = [
    "rapid_formula_m.onnx",
    "lynxtsr/lynxtsr_eyes_splitter.onnx",
    "lynxtsr/lynxtsr_head.onnx",
]
CPU_MODEL = ["pp_doclayoutv4.onnx", *SHARED_MODELS]
GPU_MODEL = CPU_MODEL
NPU_MODEL = ["doclayout_yolo_docstructbench_imgsz1024.onnx", *SHARED_MODELS]


class DownloadFile:
    BLOCK_SIZE = 64 * 1024
    REQUEST_TIMEOUT = 60

    @classmethod
    def run(cls, input_params: DownloadFileInput):
        device_mode = (
            os.getenv("RAPID_DOC_DEVICE_MODE", "").strip()
            or os.getenv("MINERU_DEVICE_MODE", "").strip()
            or "cpu"
        )
        if device_mode.startswith('cuda'):
            default_model = GPU_MODEL
        elif device_mode.startswith('npu'):
            default_model = NPU_MODEL
        elif device_mode == 'all':
            default_model = set(CPU_MODEL + GPU_MODEL + NPU_MODEL)
        else:
            default_model = CPU_MODEL
        if not any(k in input_params.file_url for k in default_model):
            return

        save_path = Path(input_params.save_path)

        cls._ensure_parent_dir_exists(save_path)
        if cls._should_skip_download(save_path, input_params.sha256):
            return

        # Publish only a complete, verified file. Each concurrent caller owns its temp file.
        with cls._make_http_request(input_params.file_url) as response:
            partial = save_path.with_name(f".{save_path.name}.{uuid4().hex}.part")
            try:
                cls._save_response_with_progress(response, partial)
                if input_params.sha256 and not cls.check_file_sha256(partial, input_params.sha256):
                    raise DownloadFileException(f"SHA-256 mismatch for {save_path.name}")
                partial.replace(save_path)
                logger.info("Successfully saved to: {}", save_path)
            finally:
                partial.unlink(missing_ok=True)

    @staticmethod
    def _ensure_parent_dir_exists(path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def _should_skip_download(
        cls, path: Path, expected_sha256: Optional[str]
    ) -> bool:
        if not path.exists():
            return False

        if expected_sha256 is None:
            logger.info("File exists (no checksum verification): {}", path)
            return True

        if cls.check_file_sha256(path, expected_sha256):
            logger.info("File exists and is valid: {}", path)
            return True

        logger.warning("File exists but is invalid, redownloading: {}", path)
        return False

    @classmethod
    def _make_http_request(cls, url: str) -> requests.Response:
        logger.info("Initiating download: {}", url)
        try:
            response = requests.get(url, stream=True, timeout=cls.REQUEST_TIMEOUT)
            response.raise_for_status()  # Raises HTTPError for 4XX/5XX
            return response
        except requests.RequestException as e:
            logger.error("Download failed: {}", url)
            raise DownloadFileException(f"Failed to download {url}") from e

    @classmethod
    def _save_response_with_progress(
        cls, response: requests.Response, save_path: Path
    ) -> None:
        total_size = int(response.headers.get("content-length", 0))
        logger.info("Download size: {:.2f}MB", total_size / 1024 / 1024)

        with tqdm(
            total=total_size,
            unit="iB",
            unit_scale=True,
            disable=not cls.check_is_atty(),
        ) as progress_bar:
            with open(save_path, "xb") as output_file:
                for chunk in response.iter_content(chunk_size=cls.BLOCK_SIZE):
                    progress_bar.update(len(chunk))
                    output_file.write(chunk)


    @staticmethod
    def check_file_sha256(file_path: Union[str, Path], gt_sha256: str) -> bool:
        return get_file_sha256(file_path) == gt_sha256

    @staticmethod
    def check_is_atty() -> bool:
        try:
            is_interactive = sys.stderr.isatty()
        except AttributeError:
            return False
        return is_interactive


class DownloadFileException(Exception):
    pass


def get_file_sha256(file_path: Union[str, Path], chunk_size: int = 65536) -> str:
    with open(file_path, "rb") as file:
        sha_signature = hashlib.sha256()
        while True:
            chunk = file.read(chunk_size)
            if not chunk:
                break
            sha_signature.update(chunk)

    return sha_signature.hexdigest()
