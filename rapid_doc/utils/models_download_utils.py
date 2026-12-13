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

def _iter_ocr_model_configs(value):
    """Yield model records, skipping alias strings and routing metadata."""
    if not isinstance(value, (dict, DictConfig)):
        return
    if "model_dir" in value:
        yield value
        return
    for child in value.values():
        yield from _iter_ocr_model_configs(child)


def ocr_download(mineru_models_dir, models_pkg, configs_pkg):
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

    for engin_name, engin_info in model_map.items(): # model_info为onnxruntime层级
        if engin_name in ['openvino', 'torch', 'fonts']:
            if engin_name == 'fonts':
                for lang, font_info in engin_info.items():
                    font_path = font_info["path"]
                    font_sha256 = font_info["SHA256"]

                    font_save_model_path = (
                            model_dir / Path(font_path).name
                    )
                    download_params = DownloadFileInput(
                        file_url=font_path,
                        sha256=font_sha256,
                        save_path=font_save_model_path,
                    )
                    DownloadFile.run(download_params)
            else:
                for model_info in _iter_ocr_model_configs(engin_info):
                    dict_download_url = model_info.get("dict_url")
                    if dict_download_url:
                        dict_path = model_dir / Path(dict_download_url).name
                        if not dict_path.exists():
                            DownloadFile.run(
                                DownloadFileInput(
                                    file_url=dict_download_url,
                                    sha256=None,
                                    save_path=dict_path,
                                )
                            )
                    model_path = model_dir / Path(model_info["model_dir"]).name
                    DownloadFile.run(
                        DownloadFileInput(
                            file_url=model_info["model_dir"],
                            sha256=model_info["SHA256"],
                            save_path=model_path,
                        )
                    )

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

        # 下载OCR模型
        logger.info('开始下载OCR模型...')
        import rapidocr.models as ocr_models_pkg
        import rapidocr as ocr_configs_pkg
        ocr_download(mineru_models_dir, ocr_models_pkg, ocr_configs_pkg)
        logger.info('所有模型下载完成: success download')
        return True
    except Exception as e:
        logger.error(f'模型下载失败: {e}')
        return False

if __name__ == '__main__':
    # os.environ['RAPID_MODELS_DIR'] = r'D:\CodeProjects\doc\RapidAI\models' #模型文件存储目录，如果不设置会默认下载到rapid_doc项目里面
    os.environ["RAPID_DOC_DEVICE_MODE"] = "cpu" # cpu、cuda、npu、all（all只是用来下载）
    success = download_pipeline_models()
    sys.exit(0 if success else 1)
