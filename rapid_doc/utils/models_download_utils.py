import sys
from pathlib import Path
from typing import Union
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from rapid_doc.utils.download_file import DownloadFileInput, DownloadFile


def read_yaml(file_path: Union[str, Path]) -> DictConfig:
    return OmegaConf.load(file_path)


def default_download(mineru_models_dir, models_pkg, configs_pkg, *, loader=None):
    from rapid_doc.model.common import registry

    model_dir = registry.model_directory(mineru_models_dir)
    if isinstance(configs_pkg, str):
        model_map = registry.catalog()[configs_pkg]
    else:
        model_map = (loader or read_yaml)(Path(configs_pkg.__file__).with_name("default_models.yaml"))

    for model_name, model_info in model_map.items():
        if isinstance(model_info.get("SHA256"), (dict, DictConfig)):
            # multi_models
            model_root_dir = model_info["model_dir_or_path"]
            save_model_dir = model_dir / model_info.get(
                "cache_subdir", Path(model_root_dir).name
            )
            for file_name, sha256 in model_info["SHA256"].items():
                save_path = save_model_dir / file_name
                if model_name == "lynxtsr" and not save_path.exists():
                    old = file_name.removeprefix("lynxtsr_")
                    legacy = (model_dir / old, model_dir / "lynxtsr" / old)
                    if any(
                        p.is_file() and DownloadFile.check_file_sha256(p, sha256)
                        for p in legacy
                    ):
                        continue

                download_params = DownloadFileInput(
                    file_url=f"{model_root_dir}/{file_name}",
                    sha256=sha256,
                    save_path=save_path,
                )
                DownloadFile.run(download_params)
        else:
            entries = (
                model_info.values()
                if model_name in ("onnxruntime", "openvino")
                else [model_info]
            )
            for entry in entries:
                url = entry["model_dir_or_path"]
                DownloadFile.run(
                    DownloadFileInput(url, model_dir / Path(url).name, entry["SHA256"])
                )


def download_pipeline_models():
    """下载Pipeline模型"""
    try:
        from rapid_doc.model.common import registry
        directory = registry.model_directory()
        for package in ("layout", "formula", "table", "common"):
            default_download(directory, None, package)
        logger.info("所有模型下载完成: success download")
        return True
    except Exception as e:
        logger.error(f"模型下载失败: {e}")
        return False


if __name__ == "__main__":
    sys.exit(0 if download_pipeline_models() else 1)
