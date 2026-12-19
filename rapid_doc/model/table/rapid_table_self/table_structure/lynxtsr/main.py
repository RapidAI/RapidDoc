"""FP32 LynxTSR structure recognition with RapidDoc OCR."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import numpy as np
from loguru import logger

from ...inference_engine.base import get_engine
from ...utils.typings import EngineType
from ..table_transformer.main import cells_to_result, ocr_to_tokens
from . import glue
from .grid import build_cells
from .reread import refine_cell_text

_SIZE = int(glue.CANVAS)
_SPLITTER_OUTPUTS = tuple(f"fetch_name_{index}" for index in range(5))
_FEATURE_SHAPES = ((1, 96, 122, 122), (1, 96, 61, 61))


class _CudaFeatureBindings:
    """One table at a time, with fixed GPU buffers shared by the two sessions."""

    def __init__(self, splitter, merger, device_id):
        from onnxruntime import OrtValue

        self.splitter = splitter
        self.merger = merger

        def buffer(shape, dtype):
            return OrtValue.ortvalue_from_shape_and_type(shape, dtype, "cuda", device_id)

        self.canvas = buffer((1, _SIZE, _SIZE, 3), np.uint8)
        self.scores = [buffer((1, width), np.float32) for width in (244, 244, 64)]
        self.features = [buffer(shape, np.float32) for shape in _FEATURE_SHAPES]
        self.split_binding = splitter.io_binding()
        self.split_binding.bind_ortvalue_input("canvas", self.canvas)
        for name, value in zip(_SPLITTER_OUTPUTS, self.scores + self.features):
            self.split_binding.bind_ortvalue_output(name, value)

    def split(self, canvas):
        self.canvas.update_inplace(canvas)
        self.splitter.run_with_iobinding(self.split_binding)
        return [scores.numpy() for scores in self.scores]

    def merge(self, boxes):
        # ORT reuses bound output buffers across runs. The head's output
        # dimensions change with every grid, so only share the fixed features.
        binding = self.merger.io_binding()
        for name, value in zip(("f0", "f1"), self.features):
            binding.bind_ortvalue_input(name, value)
        binding.bind_cpu_input("boxes", boxes)
        for name in ("cell", "row"):
            binding.bind_output(name, "cpu")
        self.merger.run_with_iobinding(binding)
        return binding.copy_outputs_to_cpu()


class LynxTSRRecognition:
    def __init__(self, cfg):
        engine = EngineType(cfg.get("engine_type") or EngineType.ONNXRUNTIME)
        if engine != EngineType.ONNXRUNTIME:
            raise ValueError("LynxTSR requires ONNX Runtime")
        paths = cfg["model_dir_or_path"]
        if not isinstance(paths, dict):
            directory = Path(paths)
            if not directory.is_dir():
                raise ValueError("LynxTSR needs a directory containing lynxtsr_eyes_splitter.onnx and lynxtsr_head.onnx")
            paths = {}
            for name in ("eyes_splitter", "head"):
                old = f"{name}.onnx"
                preferred = directory / f"lynxtsr_{old}"
                candidates = (preferred, directory / old, directory / "lynxtsr" / old)
                paths[name] = next((p for p in candidates if p.is_file()), preferred)
        if not {"eyes_splitter", "head"} <= paths.keys():
            raise ValueError("LynxTSR requires eyes_splitter and head model paths")

        factory = get_engine(engine)
        options = dict(cfg["engine_cfg"])
        capture = options.pop("lynxtsr_cuda_graph", False)
        options["cuda_ep_cfg.enable_cuda_graph"] = "0"

        def open_model(name, graph=False):
            engine_cfg = dict(options)
            if graph:
                engine_cfg["cuda_ep_cfg.enable_cuda_graph"] = "1"
            return factory(dict(cfg, engine_type=engine, engine_cfg=engine_cfg,
                                model_dir_or_path=paths[name])).session

        self.merger = open_model("head")
        device = "CUDAExecutionProvider"

        def open_splitter(graph=False):
            splitter = open_model("eyes_splitter", graph)
            if (tuple(x.name for x in splitter.get_inputs()) != ("canvas",)
                    or tuple(x.name for x in splitter.get_outputs()) != _SPLITTER_OUTPUTS):
                raise ValueError("Expected the released LynxTSR FP32 splitter")
            bindings = None
            if splitter.get_providers()[0] == self.merger.get_providers()[0] == device:
                device_id = int(splitter.get_provider_options()[device].get("device_id", 0))
                merger_id = int(self.merger.get_provider_options()[device].get("device_id", 0))
                if device_id != merger_id:
                    raise ValueError("LynxTSR splitter and head must use the same CUDA device")
                bindings = _CudaFeatureBindings(splitter, self.merger, device_id)
            if graph:
                if bindings is None:
                    raise RuntimeError("LynxTSR CUDA Graph requires both sessions on CUDA")
                bindings.split(np.zeros((1, _SIZE, _SIZE, 3), dtype=np.uint8))
            return splitter, bindings

        if (tuple(x.name for x in self.merger.get_inputs()) != ("f0", "f1", "boxes")
                or tuple(x.name for x in self.merger.get_outputs()) != ("cell", "row")):
            raise ValueError("Expected the released LynxTSR head")
        if capture and self.merger.get_providers()[0] == device:
            try:
                self.splitter, self.cuda = open_splitter(graph=True)
            except Exception as exc:
                logger.warning("LynxTSR CUDA Graph unavailable, using regular execution: {}", exc)
                self.splitter, self.cuda = open_splitter()
        else:
            self.splitter, self.cuda = open_splitter()
        self.lock = Lock()

    def detect_grid(self, image, pool):
        height, width = image.shape[:2]
        if not height or not width:
            raise ValueError("LynxTSR requires a nonempty table image")
        canvas = np.empty((1, _SIZE, _SIZE, 3), dtype=np.uint8)
        down, across = glue.canvas_into(image, canvas[0])
        text = pool.submit(glue.text_map, canvas[0], (height, width))
        if self.cuda:
            row_scores, column_scores, count = self.cuda.split(canvas)
        else:
            row_scores, column_scores, count, f0, f1 = self.splitter.run(None, {"canvas": canvas})
        row_scores[0, down:] = -1e9
        row_cuts = glue.row_cuts(row_scores[0])
        column_cuts = glue.column_cuts(column_scores[0], across, count[0].argmax(), text.result())
        scale = glue.CANVAS / max(height, width)
        ye = [0.0] + [(q + 0.5) * glue.BAND for q in row_cuts] + [height * scale]
        xe = [0.0] + [(q + 0.5) * glue.BAND for q in column_cuts] + [width * scale]
        nr, nc = len(ye) - 1, len(xe) - 1
        if nr * nc > glue.MAX_CELLS:
            grid = np.zeros((nr, nc), dtype=np.int64)
            rows, columns = range(nr), range(nc)
        else:
            boxes = glue.cell_boxes(xe, ye)
            if self.cuda:
                scores, row = self.cuda.merge(boxes)
            else:
                scores, row = self.merger.run(None, {"f0": f0, "f1": f1, "boxes": boxes})
            grid, rows, columns = glue.printer(scores, row)
        return grid, [ye[q] / scale for q in rows] + [ye[-1] / scale], [
            xe[q] / scale for q in columns] + [xe[-1] / scale]

    def __call__(self, images, ocr_results, *, token_cells=None,
                 cross_cell_ocr=None, protected_token_count=0):
        if len(images) != len(ocr_results):
            raise ValueError("LynxTSR image/OCR batch length mismatch")
        htmls, boxes, logic = [], [], []
        with ThreadPoolExecutor(max_workers=1) as pool:
            for image, ocr in zip(images, ocr_results):
                with self.lock:
                    grid, rows, columns = self.detect_grid(image, pool)
                cells = build_cells(grid, rows, columns, ocr_to_tokens(ocr))
                if cross_cell_ocr is not None:
                    refine_cell_text(image, cells, rows, columns, ocr, cross_cell_ocr,
                                     protected_token_count)
                html, cell_boxes, points = cells_to_result(
                    cells, (image.shape[1], image.shape[0]), token_cells)
                htmls.append(html)
                boxes.append(cell_boxes)
                logic.append(points)
        return htmls, boxes, logic
