# Adapted from RapidOCR 3.10.0 for RapidDoc. See runtime/NOTICE.txt.
# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Union

from omegaconf import DictConfig, OmegaConf

from rapid_doc.model.common.session import EngineType, engine_config, engine_option_key


class ParseParams(OmegaConf):
    @classmethod
    def load(cls, file_path: Union[str, Path]) -> DictConfig:
        cfg = OmegaConf.load(file_path)
        engines = cfg.get("EngineConfig", {})
        engines["onnxruntime"] = engine_config("ocr", engines.get("onnxruntime"))
        cfg.EngineConfig = engines

        for task in (cfg.Det, cfg.Rec):
            task.engine_type = EngineType(task.engine_type)
        return cfg

    @classmethod
    def update_batch(cls, cfg: DictConfig, params: Dict[str, Any]) -> DictConfig:
        global_keys = list(OmegaConf.to_container(cfg.Global).keys())
        section_keys = set(OmegaConf.to_container(cfg).keys())
        for k, v in params.items():
            key_parts = k.split(".")
            if len(key_parts) < 2 or not all(key_parts):
                raise ValueError(f"{k} is not a valid key.")

            section = key_parts[0]
            if section not in section_keys:
                raise ValueError(f"{k} is not a valid key.")

            if section == "Global" and (
                len(key_parts) != 2 or key_parts[1] not in global_keys
            ):
                raise ValueError(f"{k} is not a valid key.")

            if key_parts[-1] == "engine_type":
                v = EngineType(v.value if isinstance(v, Enum) else v)
            if k.startswith("EngineConfig.onnxruntime."):
                k = "EngineConfig.onnxruntime." + engine_option_key(k.split(".", 2)[2])
            cls.update(cfg, k, v)
        return cfg
