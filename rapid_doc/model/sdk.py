"""Public one-image and batch adapters. Model-specific imports stay lazy."""

from dataclasses import dataclass, field, replace
import json
from pathlib import Path

import numpy as np


def _json_default(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"Cannot export {type(value).__name__}")


@dataclass
class ModelResult:
    task: str
    img: np.ndarray = field(repr=False)
    data: dict
    crops: list = field(default_factory=list, repr=False)

    def __getattr__(self, name):
        try:
            return self.__dict__["data"][name]
        except KeyError:
            raise AttributeError(name) from None

    def to_json(self, path=None):
        """Export predictions only. Never serialize image buffers."""
        text = json.dumps(
            {"task": self.task, **self.data}, default=_json_default, ensure_ascii=False, allow_nan=False
        )
        if path is not None:
            _write(path, text)
        return text

    def to_text(self, path=None):
        if self.task == "table" and path is not None and Path(path).suffix.lower() in (".htm", ".html"):
            return self.to_html(path)
        text = self.data.get("text", self.data.get("latex", self.data.get("html")))
        if text is None:
            text = str(self.angle) if self.task == "orientation" else "\n".join(self.class_names or [])
        if path is not None:
            _write(path, text)
        return text

    def to_html(self, path=None):
        if self.task != "table":
            raise ValueError("HTML export requires a table")
        from .table.rapid_table_self.utils.vis import VisTable

        html = VisTable.insert_border_style(self.html)
        if path is not None:
            _write(path, html)
        return html

    def crop(self):
        """Return layout regions or rectified seal text strips in detection order."""
        if self.task == "seal":
            return self.crops
        if self.task != "layout":
            raise ValueError("crop() requires layout or seal results")
        from .layout.rapid_layout_self.utils.typings import RapidLayoutOutput

        return RapidLayoutOutput(img=self.img, **self.data).crop()

    def vis(self, save_path=None, *, mode=None, show_order=None, show_score=None):
        from .common.preview import render

        return render(self, save_path, mode=mode, show_order=show_order, show_score=show_score)


def _write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class _Model:
    def __call__(self, source, **options):
        batch = isinstance(source, (list, tuple))
        items = list(source) if batch else [source]
        if not items:
            return []
        if "batch_size" in options:
            size = options["batch_size"]
            if type(size) is not int or size < 1:
                raise ValueError("batch_size must be a positive integer")
        results = self._batch(items, **options)
        if len(results) != len(items):
            raise RuntimeError("Model result count differs from input count")
        return results if batch else results[0]

    def _batch(self, items, **options):
        return [self._one(item, **options) for item in items]


def _config(cls, cfg, options):
    if cfg is None or isinstance(cfg, dict):
        return cls(**{**(cfg or {}), **options})
    if options:
        raise TypeError("Pass either a config object or keyword options")
    return cfg


def _rgb_source(item):
    # Layout, formula and orientation consume RGB. Their existing file loaders
    # already return RGB, whereas public ndarray input follows OpenCV (BGR).
    if isinstance(item, np.ndarray) and item.ndim == 3 and item.shape[2] == 3:
        return np.ascontiguousarray(item[..., ::-1])
    return item


class RapidLayout(_Model):
    def __init__(self, cfg=None, **options):
        from .layout.rapid_layout_self import RapidLayout as Engine, RapidLayoutInput, ModelType

        cfg = _config(RapidLayoutInput, cfg, options)
        self.engine = Engine(replace(cfg, model_type=ModelType(cfg.model_type)))

    def _batch(self, items, **options):
        return [
            ModelResult(
                "layout", out.img[..., ::-1], {k: v for k, v in vars(out).items() if k != "img"}
            )
            for out in self.engine([_rgb_source(item) for item in items], **options)
        ]


class RapidFormula(_Model):
    def __init__(self, cfg=None, **options):
        from .formula.rapid_formula_self import RapidFormula as Engine, RapidFormulaInput

        self.engine = Engine(_config(RapidFormulaInput, cfg, options))

    def _batch(self, items, **options):
        return [
            ModelResult(
                "formula", out.img[..., ::-1], dict(latex=out.rec_formula or "", elapse=out.elapse)
            )
            for out in self.engine([_rgb_source(item) for item in items], **options)
        ]


def _ocr_params(params):
    from rapid_doc.utils.config_reader import get_device
    from .ocr.onnx_ops_session import configure_cuda_onnx

    params = dict(params or {})
    device = get_device()
    if device.startswith("cuda"):
        for role in ("Det", "Rec"):
            params.setdefault(f"{role}.engine_type", "onnxruntime")
        configure_cuda_onnx(params, device)
    return params


class RapidTable(_Model):
    def __init__(self, cfg=None, **options):
        from .table.rapid_table_self import RapidTable as Engine, RapidTableInput

        cfg = _config(RapidTableInput, cfg, options)
        self.engine = Engine(replace(cfg, ocr_params=_ocr_params(cfg.ocr_params)))

    def _batch(self, items, **options):
        out = self.engine(items, **options)
        return [
            ModelResult(
                "table",
                img,
                dict(
                    html=out.pred_htmls[i] or "",
                    cell_bboxes=out.cell_bboxes[i],
                    logic_points=out.logic_points[i],
                    elapse=out.elapse,
                ),
            )
            for i, img in enumerate(out.imgs)
        ]


def _bounds(points):
    points = np.asarray(points).reshape(-1, 2)
    return [*points.min(axis=0).tolist(), *points.max(axis=0).tolist()]


def _lines(texts, boxes):
    """Join adjacent fragments for plain text only, preserving detection identities."""
    lines = []
    previous = None
    for text, box in zip(texts, boxes):
        if not text:
            continue
        x, y, right, bottom = box
        if previous is not None:
            px, py, pr, pb = previous
            height = min(bottom - y, pb - py)
            gap = max(x, px) - min(right, pr)
            top, end = max(y, py), min(bottom, pb)
            if height > 0 and end - top >= 0.8 * height and 0 <= gap <= height:
                a, b = (text, lines[-1]) if x < px else (lines[-1], text)
                space = all(c.isascii() and c.isalnum() for c in (a[-1], b[0]))
                lines[-1] = a + (" " if space else "") + b
                previous = min(x, px), top, max(right, pr), end
                continue
        previous = box
        lines.append(text)
    return lines


def _ocr_data(out, reading_order, merge_fragments):
    boxes = getattr(out, "boxes", None)
    texts = getattr(out, "txts", None)
    scores = getattr(out, "scores", None)
    words = getattr(out, "word_results", None)
    n = len(boxes) if boxes is not None else 0
    order = list(range(n))
    if reading_order and n > 1:
        from .reading_order.xycut_plus import xycut_plus_sort

        try:
            bounds = [_bounds(box) for box in boxes]
            candidate = (
                xycut_plus_sort(bounds, stable=True)
                if all(int(x) < int(right) and int(y) < int(bottom) for x, y, right, bottom in bounds)
                else order
            )
        except (ValueError, RecursionError, IndexError, ZeroDivisionError):
            candidate = order
        if sorted(candidate) == order:
            order = candidate
            boxes = np.asarray(boxes)[order]
            if texts is not None:
                texts = tuple(texts[i] for i in order)
            if scores is not None:
                scores = tuple(scores[i] for i in order)
            if words is not None and len(words) == n:
                words = tuple(words[i] for i in order)
    texts = () if texts is None else texts
    lines = texts
    if merge_fragments and n and len(texts) == n:
        lines = _lines(texts, map(_bounds, boxes))
    data = dict(
        boxes=[] if boxes is None else boxes,
        txts=texts,
        scores=[] if scores is None else scores,
        orders=order,
        text="\n".join(lines),
        elapse=out.elapse,
    )
    if words is not None and len(words) and words[0] is not None and texts:
        data["word_results"] = words
    return data


class RapidOCR(_Model):
    def __init__(self, config_path=None, params=None, *, reading_order=True, merge_fragments=False):
        from .ocr.runtime import RapidOCR as Engine

        self.engine = Engine(
            config_path=config_path, params=_ocr_params(params) if config_path is None else params
        )
        self.reading_order = reading_order
        self.merge_fragments = merge_fragments

    def _one(self, item, *, reading_order=None, merge_fragments=None, **options):
        image = self.engine.load_img(item)
        out = self.engine(image, **options)
        data = _ocr_data(
            out,
            self.reading_order if reading_order is None else reading_order,
            self.merge_fragments if merge_fragments is None else merge_fragments,
        )
        return ModelResult("ocr", image, data)


class RapidSeal(_Model):
    """Recognize curved text on an already localized seal."""

    def __init__(self, ocr_config=None):
        from .ocr.rapid_ocr import RapidOcrModel

        self.engine = RapidOcrModel(is_seal=True, ocr_config=ocr_config)

    def _one(self, item):
        image = self.engine.ocr_engine.load_img(item)
        crops = []
        boxes, rec = self.engine(image, seal_crops=crops)
        rec = rec or []
        texts = [s for s, _ in rec]
        return ModelResult(
            "seal",
            image,
            dict(boxes=boxes or [], txts=texts, scores=[v for _, v in rec], text="\n".join(texts)),
            crops,
        )


class RapidOrientation(_Model):
    def __init__(self, model_path=None, *, engine_cfg=None):
        from .orientation.rapid_orientation import RapidOrientation as Engine
        from .common.image import LoadImage

        self.engine = Engine(model_path=model_path, engine_cfg=engine_cfg)
        self.load = LoadImage()

    def _one(self, item):
        image = self.load(_rgb_source(item))
        angle, score, margin, elapsed = self.engine.predict_scores(image)
        return ModelResult(
            "orientation",
            image[..., ::-1],
            dict(angle=int(angle), score=score, margin=margin, elapse=elapsed),
        )
