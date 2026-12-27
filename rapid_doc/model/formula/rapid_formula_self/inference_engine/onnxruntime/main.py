import json
import os
import traceback
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from rapid_doc.backend.ort_runtime import (
    auto_device,
    create_model_session,
    requested_device,
)
from rapid_doc.model.common.onnx import ONNXRuntimeError, OnnxSessionMixin

from ...model_handler.utils import ModelProcessor
from ...utils.logger import Logger
from ...utils.typings import RapidFormulaInput
from ..base import InferSession


def _is_unified_formula(path):
    from .rapidformula import load_supported

    return load_supported(Path(path)) is not None


def _inset_formula(x):
    """Bilinear resize with an eight-pixel replicated margin on all sides."""
    h, w = x.shape[-2:]
    if h != w or h <= 16:
        raise ValueError("Expected square formula input larger than 16 pixels")
    inner = h - 16
    axis = (np.arange(inner) + 0.5) * (h / inner) - 0.5
    lo = axis.astype(int)
    a = (axis - lo).astype(np.float32)
    y = x[..., lo] * (1 - a) + x[..., lo + 1] * a
    y = y[:, :, lo, :] * (1 - a[:, None]) + y[:, :, lo + 1, :] * a[:, None]
    return np.pad(y, ((0, 0), (0, 0), (8, 8), (8, 8)), mode="edge")


class OrtInferSession(OnnxSessionMixin, InferSession):
    def __init__(self, cfg: RapidFormulaInput):
        self.logger = Logger(logger_name=__name__).get_log()

        if cfg.model_dir_or_path is None:
            model_path = ModelProcessor.get_model_path(cfg.model_type, cfg.engine_type)
        else:
            model_path = Path(cfg.model_dir_or_path)

        model_path = self.prepare_model(model_path)
        engine_cfg = self.runtime_config(cfg.engine_cfg)

        self.decoder_session = None
        self.decoder_worker = None
        from .rapidformula import load_supported

        rapidformula = load_supported(Path(model_path))
        self.unified = rapidformula is not None
        requested = requested_device(engine_cfg)
        mode = auto_device() if requested == "auto" else requested
        if self.unified and mode.partition(":")[0] in ("dml", "directml"):
            # Keep the complete RapidFormula-M graph on CPU, including the encoder.
            mode = requested = "cpu"
        if (self.unified and mode.partition(":")[0] in ("cpu", "cuda", "webgpu")
                and os.getenv("RAPID_DOC_FORMULA_CONSISTENT", "1") == "1"):
            self._open_consistent(rapidformula, engine_cfg, mode, requested)
            self.rapidformula_v1 = True
            return
        if mode.partition(":")[0] in ("webgpu", "dml", "directml"):
            # Keep the recurrent loop on CPU. DirectML otherwise synchronizes
            # with the host per token, and WebGPU cannot consume Loop captures.
            try:
                from .partition import partition_formula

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
            model_path, cfg=engine_cfg, device=requested, cuda_factory=open_cuda,
        )

    def _open_consistent(self, rapidformula, cfg, mode, requested):
        import onnxruntime as ort

        from .unified_runtime import webgpu_parts

        cfg = dict(cfg)
        cuda = mode.partition(":")[0] == "cuda"
        if int(cfg.get("intra_op_num_threads") or 0) <= 0:
            cfg["intra_op_num_threads"] = min(8 if cuda else 4, os.cpu_count() or 1)
        cfg["inter_op_num_threads"] = 1
        cfg.setdefault("cpu_spinning", cuda)
        cfg["cuda_ep_cfg"] = dict(cfg.get("cuda_ep_cfg") or {},
                                  cudnn_conv_algo_search="HEURISTIC", use_tf32="0")
        encoder, decoder = webgpu_parts(rapidformula)
        self.session = create_model_session(encoder, cfg=cfg, device=requested)
        del encoder

        native = os.getenv("RAPIDDOC_RAPIDFORMULA_CUDA_LIBRARY") if cuda else None
        device_id = int(mode.partition(":")[2] or cfg["cuda_ep_cfg"].get("device_id", 0)) if cuda else 0
        explicit = bool(native)
        if cuda and native is None and not device_id:
            from rapid_doc.backend.onnx_ops import native as ops

            name = "rapidformula_cuda.dll" if os.name == "nt" else "librapidformula_cuda.so"
            bundled = Path(ops.__file__).resolve().parent / "lib" / name
            if bundled.is_file() and self.session.get_providers()[0] == "CUDAExecutionProvider":
                native = str(bundled)
        if native:
            from .rapidformula_cuda import CudaDecoder

            if device_id or self.session.get_providers()[0] != "CUDAExecutionProvider":
                raise ValueError("RapidFormula-M CUDA decoder requires CUDA device 0")
            try:
                self.decoder_worker = CudaDecoder(decoder, native)
            except (OSError, RuntimeError, AttributeError) as exc:
                if explicit:
                    raise
                self.logger.warning("Bundled CUDA decoder unavailable, using CPU: %s", exc)
            else:
                self.native_cuda = True
                self.logger.info("RapidFormula-M native CUDA decoder: %s", native)
                return

        python = os.getenv("RAPID_DOC_FORMULA_DECODER_PYTHON")
        if python:
            from .decoder_worker import DecoderWorker
            threads = int(cfg.get("intra_op_num_threads") or 0)
            self.decoder_worker = DecoderWorker(python, decoder, threads, cfg.get("cpu_spinning", False), None)
            version = self.decoder_worker.version
        else:
            self.decoder_session = create_model_session(decoder, cfg=cfg, device="cpu")
            if mode == "cpu" and self.session.get_providers()[0] == "CPUExecutionProvider":
                from rapid_doc.utils.schedule import cpu_formula_workers
                self.cpu_crop_workers = cpu_formula_workers(cfg["intra_op_num_threads"])
            version = ort.__version__
        self.logger.info("Unified formula CPU decoder ORT %s", version)
        if version != "1.23.0":
            self.logger.warning(
                "Formula decoder uses ORT %s. For parity with the 1.23.0 reference, "
                "set RAPID_DOC_FORMULA_DECODER_PYTHON to an interpreter with ORT 1.23.0.", version
            )

    def __call__(self, input_content: np.ndarray) -> Any:
        result = self._infer(input_content)
        if self.unified and result[0].flat[-1] != 2:
            # One bounded retry for a truncated decode. Never retry a completed formula.
            result = self._infer(_inset_formula(input_content))
        return result

    def predict_once(self, image: np.ndarray) -> np.ndarray:
        """Decode one recovery candidate without starting another inset retry."""
        return self._infer(image)[0].reshape(-1)

    def _infer(self, input_content: np.ndarray) -> Any:
        input_dict = dict(zip(self.get_input_names(), [input_content]))
        try:
            if self.decoder_session is not None or self.decoder_worker is not None:
                features, = self.session.run(None, input_dict)
                if self.unified:
                    features[features == 0] = 0  # Normalize signed zero across providers.
                return self._decode(features)
            return self.session.run(self.get_output_names(), input_dict)
        except Exception as e:
            error_info = traceback.format_exc()
            raise ONNXRuntimeError(error_info) from e

    def _decode(self, features):
        if self.decoder_worker is not None:
            return self.decoder_worker(features)
        key = self.decoder_session.get_inputs()[0].name
        return self.decoder_session.run(None, {key: features})

    def decode_crops(self, inputs):
        """Overlap encoding with the previous decode, keeping at most one crop ahead."""
        from concurrent.futures import ThreadPoolExecutor

        workers = getattr(self, "cpu_crop_workers", 1)
        if workers > 1 and len(inputs) > 1:
            # Independent CPU ORT calls, with each encoder/decoder still at N=1.
            # Keep the retry path local to its crop and return in input order.
            with ThreadPoolExecutor(max_workers=workers) as pool:
                return [result[0].reshape(-1) for result in pool.map(self, inputs)]
        if (self.decoder_session is None and self.decoder_worker is None
                or self.session.get_providers()[0] == "CPUExecutionProvider"):
            return [self(x)[0].reshape(-1) for x in inputs]
        key = self.get_input_names()[0]
        outputs = []
        if getattr(self.decoder_worker, "supports_batch", False) is True:
            for start in range(0, len(inputs), 32):
                features = []
                for x in inputs[start:start + 32]:
                    row, = self.session.run(None, {key: x})
                    row[row == 0] = 0
                    features.append(row)
                outputs.extend(self.decoder_worker.decode_batch(features))
            for i, ids in enumerate(outputs):
                if ids[-1] != 2:
                    outputs[i] = self._infer(_inset_formula(inputs[i]))[0].reshape(-1)
            return outputs
        pending = None
        with ThreadPoolExecutor(max_workers=1) as executor:
            for x in inputs:
                features, = self.session.run(None, {key: x})
                features[features == 0] = 0
                if pending is not None:
                    outputs.append(pending.result()[0].reshape(-1))
                pending = executor.submit(self._decode, features)
            if pending is not None:
                outputs.append(pending.result()[0].reshape(-1))
        for i, ids in enumerate(outputs):
            if ids[-1] != 2:
                outputs[i] = self._infer(_inset_formula(inputs[i]))[0].reshape(-1)
        return outputs

    def get_output_names(self) -> List[str]:
        if self.decoder_worker is not None:
            return ["fetch_name_0"]
        return super().get_output_names()

    def get_character_list(self, key: str = "character") -> Dict[str, Any]:
        return json.loads(self.session.get_modelmeta().custom_metadata_map[key])
