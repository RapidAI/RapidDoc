import logging

from rapid_doc.model.common.logger import Logger as BaseLogger


class Logger(BaseLogger):
    component = "RapidTable"

    def __init__(self, log_level=logging.DEBUG, logger_name=None):
        super().__init__(logger_name, log_level)
