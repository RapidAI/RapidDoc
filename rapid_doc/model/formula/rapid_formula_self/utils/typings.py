from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional, Union

import numpy as np

from rapid_doc.model.common.session import EngineType

from .logger import Logger

logger = Logger(logger_name=__name__).get_log()


class ModelType(Enum):
    RAPID_FORMULA_M = "rapid_formula_m"
    RAPID_FORMULA_PDF = "rapid_formula_pdf"
    PP_FORMULANET_PLUS_S = "pp_formulanet_plus_s"
    PP_FORMULANET_PLUS_M = "pp_formulanet_plus_m"
    PP_FORMULANET_PLUS_L = "pp_formulanet_plus_l"



@dataclass
class RapidFormulaInput:
    model_type: ModelType = ModelType.RAPID_FORMULA_M
    model_dir_or_path: Union[str, Path, None] = None

    engine_type: EngineType = EngineType.ONNXRUNTIME
    engine_cfg: dict = field(default_factory=dict)


@dataclass
class RapidFormulaOutput:
    img: Optional[np.ndarray] = None
    rec_formula: Optional[str] = None
    elapse: Optional[float] = None
