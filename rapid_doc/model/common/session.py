from abc import ABC, abstractmethod
from copy import copy, deepcopy
from functools import lru_cache
from enum import Enum
from importlib import import_module
from pathlib import Path
from typing import Union

import numpy as np
from omegaconf import DictConfig, OmegaConf


class EngineType(Enum):
    ONNXRUNTIME = "onnxruntime"
    OPENVINO = "openvino"


@lru_cache(maxsize=1)
def _engine_defaults():
    return OmegaConf.load(Path(__file__).with_name("engine_cfg.yaml"))


@lru_cache(maxsize=5)
def _task_defaults(task):
    defaults = _engine_defaults()
    return OmegaConf.merge(defaults.onnxruntime, defaults[task])


def engine_option_key(key):
    """Accept the original DirectML spelling on input only."""
    prefix, dot, rest = key.partition(".")
    return "dml_ep_cfg" + dot + rest if prefix == "dm_ep_cfg" else key


def engine_config(task, overrides=None):
    """Keep cached templates private. Support nested and dotted user options."""
    cfg = deepcopy(_task_defaults(task))
    for key, value in (overrides or {}).items():
        OmegaConf.update(cfg, engine_option_key(key), value)
    return cfg


class ModelSession(ABC):
    @property
    def characters(self):
        return self.get_character_list()

    @abstractmethod
    def get_character_list(self, key="character"):
        pass

    def prepare_model(self, path):
        self._verify_model(path)
        self.model_path = Path(path)
        self.logger.info("Using %s", self.model_path)
        return self.model_path

    def runtime_config(self, overrides):
        return engine_config(self.engine_task, overrides)

    @abstractmethod
    def __init__(self, config):
        pass

    @abstractmethod
    def __call__(self, input_content: np.ndarray) -> np.ndarray:
        pass

    @staticmethod
    def _verify_model(model_path: Union[str, Path, None]):
        if model_path is None:
            raise ValueError("model_path is None!")

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"{model_path} does not exists.")

        if not model_path.is_file():
            raise FileExistsError(f"{model_path} is not a file.")

    @abstractmethod
    def have_key(self, key: str = "character") -> bool:
        pass


def resolve_engine(package, engine_type):
    if EngineType(engine_type) == EngineType.ONNXRUNTIME:
        return import_module(".onnxruntime", package).OrtInferSession

    def openvino(cfg):
        from rapid_doc.utils.device_env import device_from_env

        values = cfg if isinstance(cfg, (dict, DictConfig)) else vars(cfg)
        options = values.get("engine_cfg") or {}
        target = str(values.get("device") or "cpu").lower()
        mode = device_from_env() or ""
        device = mode if mode.startswith("openvino") else f"openvino:{target}"
        params = dict(options, openvino_device=device)
        if isinstance(cfg, dict):
            cfg = dict(cfg, engine_cfg=params)
        else:
            cfg = copy(cfg)
            cfg.engine_cfg = params
        return import_module(".onnxruntime", package).OrtInferSession(cfg)

    return openvino
