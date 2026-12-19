# Adapted from RapidOCR 3.10.0 for RapidDoc. See runtime/NOTICE.txt.
# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com
from onnxruntime import InferenceSession

from rapid_doc.backend.ort_runtime import create_model_session
from rapid_doc.model.common.onnx import (
    ONNXRuntimeError as ONNXRuntimeError,
)
from rapid_doc.model.common.onnx import (
    OnnxSessionMixin,
)

from ...utils.log import logger
from ..base import InferSession


class OrtInferSession(OnnxSessionMixin, InferSession):
    def __init__(self, cfg):
        # support custom session (PR #451)
        session = cfg.get("session", None)
        if session is not None:
            if not isinstance(session, InferenceSession):
                raise TypeError(
                    f"Expected session to be an InferenceSession, got {type(session)}"
                )

            logger.debug("Using the provided InferenceSession for inference.")
            self.session = session
            return

        model_path = self.prepare_model(cfg.model_path)
        # RapidDoc installs auto-calibrated sessions after loading OCR metadata.
        # Preserve explicitly configured provider priority for standalone OCR.
        options = cfg.engine_cfg
        device = next(
            (
                name
                for name in ("coreml", "cann", "dml", "cuda")
                if options.get("use_" + name)
            ),
            "cpu",
        )
        from rapid_doc.utils.device_env import device_from_env

        requested = options.get("openvino_device") or device_from_env()
        if requested and requested.startswith("openvino"):
            device = requested
        self.session = create_model_session(
            model_path, cfg=options, device="npu" if device == "cann" else device
        )

    def __call__(self, input_content):
        return self.run_single_input(input_content)[0]
