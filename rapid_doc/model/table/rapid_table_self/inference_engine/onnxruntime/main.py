# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com
import traceback
from typing import Any, Dict, Optional

import numpy as np
from onnxruntime import InferenceSession

from rapid_doc.backend.ort_runtime import (
    auto_device,
    create_model_session,
    requested_device,
)
from rapid_doc.model.common.onnx import ONNXRuntimeError, OnnxSessionMixin

from ...utils.logger import Logger
from ...utils.typings import ModelType
from ..base import InferSession


class OrtInferSession(OnnxSessionMixin, InferSession):
    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        self.logger = Logger(logger_name=__name__).get_log()
        self.decoder_session = None

        # support custom session (PR #451)
        session = cfg.get("session", None)
        if session is not None:
            if not isinstance(session, InferenceSession):
                raise TypeError(
                    f"Expected session to be an InferenceSession, got {type(session)}"
                )

            self.logger.debug("Using the provided InferenceSession for inference.")
            self.session = session
            return

        model_path = self.prepare_model(cfg.get("model_dir_or_path"))
        engine_cfg = self.runtime_config(cfg["engine_cfg"])

        model_type = cfg.get("model_type")
        requested = requested_device(engine_cfg)
        mode = auto_device() if requested == "auto" else requested
        # DirectML fails inside the SLANet Loop even when session creation succeeds.
        if (model_type == ModelType.SLANETPLUS and engine_cfg.get("slanet_partition", True)
                and mode.split(":")[0] in ("cuda", "dml", "directml", "webgpu")):
            try:
                from .optimization import partition_slanet

                encoder, decoder = partition_slanet(model_path)
                self.session = create_model_session(encoder, cfg=engine_cfg, device=requested)
                self.decoder_session = create_model_session(decoder, cfg=engine_cfg, device="cpu")
                return
            except Exception as exc:
                self.logger.warning("SLANet partition unavailable: %s", exc)
                if mode.startswith(("dml", "directml")):
                    if requested != "auto":
                        raise
                    self.session = create_model_session(model_path, cfg=engine_cfg, device="cpu")
                    return

        def open_cuda(sess_opt, providers):
            session = None
            if model_type == ModelType.UNET and engine_cfg.get("unet_conv_cache", True):
                try:
                    from rapid_doc.backend.onnx_ops import create_session
                    session = create_session(model_path, providers=providers, sess_options=sess_opt,
                                                  conv_api="classic", reductions=False)
                except (ImportError, OSError, ValueError, RuntimeError) as exc:
                    self.logger.warning("UNet convolution cache unavailable: %s", exc)
            if session is None:
                session = InferenceSession(model_path, sess_options=sess_opt, providers=providers)
            return session

        self.session = create_model_session(
            model_path, cfg=engine_cfg, cuda_factory=open_cuda,
        )

    def __call__(self, input_content: np.ndarray) -> np.ndarray:
        input_dict = dict(zip(self.get_input_names(), [input_content]))
        try:
            if self.decoder_session is not None:
                input_dict = {k: np.ascontiguousarray(v) for k, v in input_dict.items()}
                values = self.session.run(None, input_dict)
                encoded = dict(zip([v.name for v in self.session.get_outputs()], values))
                return self.decoder_session.run(None, {v.name: encoded[v.name] for v in self.decoder_session.get_inputs()})
            return self.session.run(self.get_output_names(), input_dict)
        except Exception as e:
            error_info = traceback.format_exc()
            raise ONNXRuntimeError(error_info) from e
