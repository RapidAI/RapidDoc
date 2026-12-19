# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com
import importlib

import cv2
import numpy as np

from rapid_doc.backend.ort_runtime import create_model_session, session_options
from rapid_doc.model.common.onnx import ONNXRuntimeError as ONNXRuntimeError
from rapid_doc.model.common.onnx import OnnxSessionMixin
from rapid_doc.model.common.session import ModelSession, engine_config
from rapid_doc.utils.device_env import device_from_env


class OrtInferSession(OnnxSessionMixin, ModelSession):
    def __init__(self, config):
        self._verify_model(config["model_path"])
        overrides = {}
        if "use_cuda" in config:
            overrides["use_cuda"] = config["use_cuda"]
        if "CUDAExecutionProvider" in config:
            overrides["cuda_ep_cfg"] = config["CUDAExecutionProvider"]
        overrides.update(config.get("engine_cfg") or {})
        cfg = engine_config("orientation", overrides)

        def options():
            opts = session_options(cfg)
            if device_from_env() == "openvino:npu":
                # RapidOrientation always submits exactly one 224x224 crop.
                opts.add_free_dimension_override_by_name("DynamicDimension.0", 1)
            return opts

        self.session = create_model_session(config["model_path"], options, cfg)

    def __call__(self, input_content):
        return self.run_single_input(input_content)


def create_operators(params):
    """
    create operators based on the config

    Args:
        params(list): a dict list, used to create some operators
    """
    assert isinstance(params, list), "operator config should be a list"
    mod = importlib.import_module(__name__)
    ops = []
    for operator in params:
        assert isinstance(operator, dict) and len(operator) == 1, "yaml format error"
        op_name = list(operator)[0]
        param = {} if operator[op_name] is None else operator[op_name]
        op = getattr(mod, op_name)(**param)
        ops.append(op)
    return ops


class ResizeImage:
    def __init__(self, size=None, resize_short=None):
        if resize_short is not None and resize_short > 0:
            self.resize_short = resize_short
            self.w, self.h = None, None
        elif size is not None:
            self.resize_short = None
            self.w = size if isinstance(size, int) else size[0]
            self.h = size if isinstance(size, int) else size[1]
        else:
            raise ValueError(
                "invalid params for ReisizeImage for '\
                'both 'size' and 'resize_short' are None"
            )

    def __call__(self, img: np.ndarray):
        img_h, img_w = img.shape[:2]

        if self.resize_short:
            percent = float(self.resize_short) / min(img_w, img_h)
            w = int(round(img_w * percent))
            h = int(round(img_h * percent))
        else:
            w = self.w
            h = self.h
        return cv2.resize(img, (w, h))


class NormalizeImage:
    def __init__(
        self,
    ):
        self.scale = np.float32(1.0 / 255.0)
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]

        shape = 1, 1, 3
        self.mean = np.array(mean).reshape(shape).astype("float32")
        self.std = np.array(std).reshape(shape).astype("float32")

    def __call__(self, img):
        img = np.array(img).astype(np.float32)
        img = (img * self.scale - self.mean) / self.std
        return img.astype(np.float32)


class ToCHWImage:
    def __init__(self):
        pass

    def __call__(self, img):
        img = np.array(img)
        return img.transpose((2, 0, 1))


class CropImage:
    def __init__(self, size):
        self.size = size
        if isinstance(size, int):
            self.size = (size, size)

    def __call__(self, img):
        w, h = self.size
        img_h, img_w = img.shape[:2]

        if img_h < h or img_w < w:
            raise ValueError(
                f"The size({h}, {w}) of CropImage must be greater than "
                f"size({img_h}, {img_w}) of image."
            )

        w_start = (img_w - w) // 2
        h_start = (img_h - h) // 2

        w_end = w_start + w
        h_end = h_start + h
        return img[h_start:h_end, w_start:w_end, :]
