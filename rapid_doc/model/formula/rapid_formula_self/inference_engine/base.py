from rapid_doc.model.common.session import EngineType, ModelSession, resolve_engine

from ..utils.logger import Logger

logger = Logger(logger_name=__name__).get_log()


class InferSession(ModelSession):
    engine_task = "formula"


def get_engine(engine_type: EngineType):
    logger.info("Using engine_name: %s", EngineType(engine_type).value)
    return resolve_engine(__package__, engine_type)
