"""Resolve the shared RapidDoc catalog without importing inference engines."""

import logging
import os
from functools import lru_cache
from pathlib import Path

import yaml

from rapid_doc.utils.cache import cache_root

from .download import DownloadFile


def model_directory(directory=None):
    return Path(
        directory
        or os.getenv("RAPID_MODELS_DIR")
        or os.getenv("RAPIDDOC_MODEL_DIR")
        or cache_root() / "models"
    ).expanduser()


@lru_cache(maxsize=1)
def catalog():
    return yaml.safe_load(
        Path(__file__).with_name("default_models.yaml").read_text(encoding="utf-8")
    )


def defaults():
    return catalog()["common"]


class ModelProcessor:
    downloader = DownloadFile
    DEFAULT_MODEL_DIR = None
    logger = logging.getLogger(__name__)

    @classmethod
    def get_single_model_path(cls, model_type, engine_type=None):
        entries = cls.model_map.get("onnxruntime", cls.model_map)
        return cls.downloader.model_path(
            entries[model_type.value], model_directory(cls.DEFAULT_MODEL_DIR), cls.logger
        )

    get_model_path = get_single_model_path


def model_path(role, directory=None):
    entry = defaults()[role]
    return Path(
        DownloadFile.model_path(
            entry, model_directory(directory), logging.getLogger(__name__)
        )
    )
