# Adapted from RapidOCR 3.10.0 for RapidDoc. See runtime/NOTICE.txt.
from .main import RapidOCR
from rapid_doc.model.common.session import EngineType

__version__ = "3.10.0"
__all__ = ["RapidOCR", "EngineType"]
