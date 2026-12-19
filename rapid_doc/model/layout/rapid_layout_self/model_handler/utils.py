from rapid_doc.model.common.registry import ModelProcessor as BaseProcessor, catalog
from ..utils.download_file import DownloadFile


class ModelProcessor(BaseProcessor):
    downloader = DownloadFile
    model_map = catalog()["layout"]
