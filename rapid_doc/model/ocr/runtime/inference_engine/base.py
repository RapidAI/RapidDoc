# Adapted from RapidOCR 3.10.0 for RapidDoc. See runtime/NOTICE.txt.
# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com

from rapid_doc.model.common.session import ModelSession, resolve_engine

from ..utils.log import logger


def get_engine(engine_type):
    return resolve_engine(__package__, engine_type)


class InferSession(ModelSession):
    logger = logger
