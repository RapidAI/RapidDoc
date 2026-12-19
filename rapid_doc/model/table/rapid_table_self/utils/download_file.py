from rapid_doc.model.common.download import (
    DownloadFile as BaseDownloadFile,
    DownloadFileException,
    DownloadFileInput,
    requests,
)

__all__ = ["DownloadFile", "DownloadFileException", "DownloadFileInput", "requests"]


class DownloadFile(BaseDownloadFile):
    BLOCK_SIZE = 1024
    MAX_RETRIES = 3
