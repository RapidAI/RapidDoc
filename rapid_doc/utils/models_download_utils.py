import os
import sys
from pathlib import Path
from typing import Union
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from rapid_doc.utils.download_file import DownloadFileInput, DownloadFile

def read_yaml(file_path: Union[str, Path]) -> DictConfig:
    return OmegaConf.load(file_path)

def default_download(mineru_models_dir, models_pkg, configs_pkg):
    if mineru_models_dir:
        model_dir = Path(mineru_models_dir)
    else:
        # 获取 models 模块的目录
        model_dir = Path(models_pkg.__path__[0])
    # 获取 configs 模块所在目录
    configs_dir = Path(configs_pkg.__file__).parent
    # 拼接 default_models.yaml 文件路径
    default_models_yaml = configs_dir / "default_models.yaml"
    model_map = read_yaml(default_models_yaml)

    for model_name, model_info in model_map.items():
        if isinstance(model_info.get('SHA256'), DictConfig):
            # multi_models
            model_root_dir = model_info["model_dir_or_path"]
            save_model_dir = model_dir / model_info.get('cache_subdir', Path(model_root_dir).name)
            for file_name, sha256 in model_info["SHA256"].items():
                save_path = save_model_dir / file_name
                if model_name == "lynxtsr" and not save_path.exists():
                    old = file_name.removeprefix("lynxtsr_")
                    legacy = (model_dir / old, model_dir / "lynxtsr" / old)
                    if any(p.is_file() and DownloadFile.check_file_sha256(p, sha256) for p in legacy):
                        continue

                download_params = DownloadFileInput(
                    file_url=f"{model_root_dir}/{file_name}",
                    sha256=sha256,
                    save_path=save_path,
                )
                DownloadFile.run(download_params)
        elif model_name in ['onnxruntime', 'torch', 'openvino']:
            for name, item_model_info in model_info.items():
                model_dir_or_path = item_model_info["model_dir_or_path"]
                sha256 = item_model_info["SHA256"]
                save_model_path = (
                        model_dir / Path(model_dir_or_path).name
                )
                download_params = DownloadFileInput(
                    file_url=model_dir_or_path,
                    sha256=sha256,
                    save_path=save_model_path,
                )
                DownloadFile.run(download_params)

                # 如果有字典文件，下载字典
                dict_download_url = item_model_info.get("dict_url")
                if dict_download_url:
                    dict_path = (model_dir / Path(dict_download_url).name)
                if dict_download_url and not Path(dict_path).exists():
                    DownloadFile.run(
                        DownloadFileInput(
                            file_url=dict_download_url,
                            sha256=None,
                            save_path=dict_path,
                        )
                    )
        else:
            model_dir_or_path = model_info["model_dir_or_path"]
            sha256 = model_info["SHA256"]

            save_model_path = (
                    model_dir / Path(model_dir_or_path).name
            )
            download_params = DownloadFileInput(
                file_url=model_dir_or_path,
                sha256=sha256,
                save_path=save_model_path,
            )
            DownloadFile.run(download_params)

def download_pipeline_models():
    """下载Pipeline模型"""
    try:
        mineru_models_dir = os.getenv('RAPID_MODELS_DIR', None)

        # 下载版面识别模型
        logger.info('开始下载版面识别模型...')
        if mineru_models_dir:
            import rapid_doc.model.layout.rapid_layout_self.configs as layout_configs_pkg
            default_download(mineru_models_dir, None, layout_configs_pkg)
        else:
            import rapid_doc.model.layout.rapid_layout_self.models as layout_models_pkg
            import rapid_doc.model.layout.rapid_layout_self.configs as layout_configs_pkg
            default_download(mineru_models_dir, layout_models_pkg, layout_configs_pkg)

        # 下载公式识别模型
        logger.info('开始下载公式识别模型...')
        if mineru_models_dir:
            import rapid_doc.model.formula.rapid_formula_self.configs as formula_configs_pkg
            default_download(mineru_models_dir, None, formula_configs_pkg)
        else:
            import rapid_doc.model.formula.rapid_formula_self.models as formula_models_pkg
            import rapid_doc.model.formula.rapid_formula_self.configs as formula_configs_pkg
            default_download(mineru_models_dir, formula_models_pkg, formula_configs_pkg)

        # 下载表格识别模型
        logger.info('开始下载表格识别模型...')
        if mineru_models_dir:
            import rapid_doc.model.table.rapid_table_self as table_configs_pkg
            default_download(mineru_models_dir, None, table_configs_pkg)
        else:
            import rapid_doc.model.table.rapid_table_self.models as table_models_pkg
            import rapid_doc.model.table.rapid_table_self as table_configs_pkg
            default_download(mineru_models_dir, table_models_pkg, table_configs_pkg)

        # OCR and table orientation weights are bundled in rapid_doc/resources.
        logger.info('所有模型下载完成: success download')
        return True
    except Exception as e:
        logger.error(f'模型下载失败: {e}')
        return False

if __name__ == '__main__':
    sys.exit(0 if download_pipeline_models() else 1)
