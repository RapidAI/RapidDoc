"""Docker and the installed CLI prefetch exactly the same verified models."""

from rapid_doc.utils.models_download_utils import (
    DownloadFile,
    default_download as _default_download,
    download_pipeline_models,
    read_yaml,
)

__all__ = ["DownloadFile", "default_download", "download_pipeline_models", "read_yaml"]


def default_download(directory, models_pkg, configs_pkg):
    return _default_download(directory, models_pkg, configs_pkg, loader=read_yaml)
