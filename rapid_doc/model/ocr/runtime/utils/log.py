# Adapted from RapidOCR 3.10.0 for RapidDoc. See runtime/NOTICE.txt.
import logging

from rapid_doc.model.common.logger import Logger


class OCRLogger(Logger):
    component = "RapidOCR"


logger = OCRLogger("RapidOCR", logging.INFO).get_log()
