"""Compatibility imports for Docker build scripts."""
from rapid_doc.utils.download_file import (
    DownloadFile, DownloadFileException, DownloadFileInput, requests,
)

__all__ = ["DownloadFile", "DownloadFileException", "DownloadFileInput", "requests"]
