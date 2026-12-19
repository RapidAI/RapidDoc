# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com
from pathlib import Path
from typing import Dict, Union

from rapid_doc.model.common.registry import ModelProcessor as BaseProcessor, catalog, model_directory
from ..utils import DownloadFile, DownloadFileInput, ModelType


class ModelProcessor(BaseProcessor):
    downloader = DownloadFile
    model_map = catalog()["table"]

    @classmethod
    def get_model_path(cls, model_type: ModelType) -> Union[str, Dict[str, str]]:
        if model_type == ModelType.LYNXTSR:
            return cls.get_multi_models_dict(model_type)
        return cls.get_single_model_path(model_type)

    @classmethod
    def get_multi_models_dict(cls, model_type: ModelType) -> Dict[str, str]:
        model_info = cls.model_map[model_type.value]

        results = {}

        model_root_dir = model_info["model_dir_or_path"]
        root = model_directory(cls.DEFAULT_MODEL_DIR)
        save_model_dir = root / model_info.get("cache_subdir", Path(model_root_dir).name)
        for file_name, sha256 in model_info["SHA256"].items():
            key = Path(file_name).stem
            save_path = save_model_dir / file_name
            if model_type == ModelType.LYNXTSR:
                key = key.removeprefix("lynxtsr_")
                old = f"{key}.onnx"
                for candidate in (save_path, root / old, root / "lynxtsr" / old):
                    if candidate.is_file() and DownloadFile.check_file_sha256(candidate, sha256):
                        results[key] = str(candidate)
                        break
                if key in results:
                    continue

            download_params = DownloadFileInput(
                file_url=f"{model_root_dir}/{file_name}",
                sha256=sha256,
                save_path=save_path,
                logger=cls.logger,
            )
            DownloadFile.run(download_params)
            if model_type == ModelType.LYNXTSR and not DownloadFile.check_file_sha256(save_path, sha256):
                raise ValueError(f"LynxTSR model checksum mismatch: {save_path}")
            results[key] = str(save_path)

        return results
