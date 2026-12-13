import json
import os
from copy import deepcopy
import traceback
from pathlib import Path
from typing import Any, List, Dict

import numpy as np

from ...model_handler.utils import ModelProcessor
from ...utils.logger import Logger
from ...utils.typings import RapidFormulaInput
from ..base import InferSession
from rapid_doc.backend.ort_runtime import auto_device, create_model_session, requested_device


class OrtInferSession(InferSession):
    def __init__(self, cfg: RapidFormulaInput):
        self.logger = Logger(logger_name=__name__).get_log()

        if cfg.model_dir_or_path is None:
            model_path = ModelProcessor.get_model_path(cfg.model_type, cfg.engine_type)
        else:
            model_path = Path(cfg.model_dir_or_path)

        self._verify_model(model_path)
        self.logger.info(f"Using {model_path}")

        engine_cfg = self.update_params(
            deepcopy(self.engine_cfg[cfg.engine_type.value]), cfg.engine_cfg
        )

        self.decoder_session = None
        requested = requested_device(engine_cfg)
        mode = auto_device() if requested == "auto" else requested
        project = os.getenv("RAPID_DOC_FORMULA_PROJECTION") == "1"
        if project and mode == "cpu":
            try:
                from rapid_doc.backend.formula_projection import hoist, load_original

                model = load_original(model_path)
                if model is not None:
                    source = hoist(model).SerializeToString()
                    del model
                    self.session = create_model_session(source, cfg=engine_cfg, device="cpu")
                    return
            except Exception as exc:
                self.logger.warning("Formula projection failed, retrying original model: %s", exc)
        if mode.partition(":")[0] in ("webgpu", "dml", "directml"):
            # Keep the recurrent loop on CPU. DirectML otherwise synchronizes
            # with the host per token, and WebGPU cannot consume Loop captures.
            try:
                from .partition import partition_formula

                try:
                    if project:
                        encoder, decoder = partition_formula(model_path, project=True)
                    else:
                        encoder, decoder = partition_formula(model_path)
                    decoder_session = create_model_session(decoder, cfg=engine_cfg, device="cpu")
                except Exception as exc:
                    if not project:
                        raise
                    self.logger.warning("Formula projection failed, retrying original split: %s", exc)
                    encoder, decoder = partition_formula(model_path)
                    decoder_session = create_model_session(decoder, cfg=engine_cfg, device="cpu")
                self.session = create_model_session(encoder, cfg=engine_cfg, device=requested)
                self.decoder_session = decoder_session
                return
            except Exception as exc:
                # A custom graph can still run intact on DirectML.
                if mode == "webgpu" and requested != "auto":
                    raise
                fallback = "cpu" if mode == "webgpu" else requested
                self.logger.warning("%s formula split failed, using original graph (%s): %s", mode, fallback, exc)
                self.session = create_model_session(model_path, cfg=engine_cfg, device=fallback)
                return

        def open_cuda(sess_opt, providers):
            from rapid_doc.backend.onnx_ops import create_formula_session

            session = create_formula_session(
                model_path, sess_options=sess_opt, providers=providers,
                enabled=engine_cfg.get("onnx_ops", True),
                library=engine_cfg.get("onnx_ops_library"),
                fallback=engine_cfg.get("onnx_ops_fallback", True),
            )
            self.logger.info("Formula ONNX optimization: %s", session.optimization_report)
            return session

        self.session = create_model_session(
            model_path, cfg=engine_cfg, cuda_factory=open_cuda,
        )

    def __call__(self, input_content: np.ndarray) -> Any:
        input_dict = dict(zip(self.get_input_names(), [input_content]))
        try:
            if self.decoder_session is not None:
                features, = self.session.run(None, input_dict)
                return self.decoder_session.run(None, {self.decoder_session.get_inputs()[0].name: features})
            return self.session.run(self.get_output_names(), input_dict)
        except Exception as e:
            error_info = traceback.format_exc()
            raise ONNXRuntimeError(error_info) from e

    def get_input_names(self) -> List[str]:
        return [v.name for v in self.session.get_inputs()]

    def get_output_names(self) -> List[str]:
        return [v.name for v in (self.decoder_session or self.session).get_outputs()]

    @property
    def characters(self):
        return self.get_character_list()

    def get_character_list(self, key: str = "character") -> Dict[str, Any]:
        meta_dict = self.session.get_modelmeta().custom_metadata_map
        return json.loads(meta_dict[key])

    def have_key(self, key: str = "character") -> bool:
        meta_dict = self.session.get_modelmeta().custom_metadata_map
        if key in meta_dict.keys():
            return True
        return False


class ONNXRuntimeError(Exception):
    pass
