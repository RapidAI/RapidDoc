from typing import Any, List

import numpy as np

from ..inference_engine.base import InferSession
from rapid_doc.model.common.logger import Logger
from ..utils.typings import RapidLayoutInput, RapidLayoutOutput
from .pp_doclayout import PPDocLayoutModelHandler


class ModelHandler:
    def __init__(self, cfg: RapidLayoutInput, session: InferSession):
        self.logger = Logger(logger_name=__name__).get_log()
        self.model_processors = self._init_handler(cfg, session)

    def _init_handler(self, cfg: RapidLayoutInput, session: InferSession) -> Any:
        model_type = cfg.model_type.value
        labels = session.characters
        self.logger.info(f"{model_type} contains {labels}")

        return PPDocLayoutModelHandler(
            labels, cfg.conf_thresh, cfg.iou_thresh, session, cfg.model_type,
            cfg.layout_shape_mode,
        )

    def __call__(self, img_list: List[np.ndarray], orient_pages=None) -> List[RapidLayoutOutput]:
        if orient_pages is None:
            return self.model_processors(img_list)
        return self.model_processors(img_list, orient_pages=orient_pages)
