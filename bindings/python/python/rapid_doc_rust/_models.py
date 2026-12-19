"""Thin host adapter for the Rust image SDK. Requires no rapid_doc installation."""

import json
from io import BytesIO
from pathlib import Path

from ._document import _read_bytes
from ._native import image_engine_type
from ._runtime import prepare_device, resource_hints


ImageEngine = image_engine_type()


def _png(source):
    if isinstance(source, (bytearray, memoryview)):
        source = bytes(source)
    if isinstance(source, (str, Path, bytes)) or hasattr(source, "read"):
        raw = _read_bytes(source, 256 * 1024 * 1024)
        if raw.startswith(b"\x89PNG\r\n\x1a\n"):
            return raw
        source = BytesIO(raw)
    from PIL import Image

    if isinstance(source, BytesIO):
        source = Image.open(source)

    if not isinstance(source, Image.Image):
        if source.ndim == 3 and source.shape[2] in (3, 4):
            source = source[..., [2, 1, 0] if source.shape[2] == 3 else [2, 1, 0, 3]]
        source = Image.fromarray(source)
    buf = BytesIO()
    source.save(buf, format="PNG")
    return buf.getvalue()


def _export(value, path):
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value, encoding="utf-8")
    return value


class ModelResult:
    def __init__(self, prediction, png):
        self._prediction = prediction
        self._png = png

    def to_json(self, path=None):
        return _export(self._prediction.to_json(), path)

    def to_text(self, path=None):
        if path is not None and Path(path).suffix.lower() in (".html", ".htm") and self.task == "table":
            return self.to_html(path)
        return _export(self._prediction.to_text(), path)

    def to_html(self, path=None):
        return _export(self._prediction.to_html(), path)

    def vis(self, save_path=None, *, mode=None, show_order=None, show_score=None):
        """Return a self-contained SVG, optionally writing a .svg file."""
        if save_path is not None and Path(save_path).suffix.lower() != ".svg":
            raise ValueError("Native model visualization requires a .svg path")
        return _export(self._prediction.vis(self._png, mode, show_order, show_score), save_path)

    def __getattr__(self, key):
        if key.startswith("_"):
            raise AttributeError(key)
        if "_fields" not in vars(self):
            self._fields = json.loads(self.to_json())
        try:
            return self._fields[key]
        except KeyError:
            raise AttributeError(key) from None


class _Model:
    def __init__(self, *, device=None, reading_order=True, merge_fragments=False, **options):
        config = {}
        if device is not None:
            config["device"] = device
        if options:
            config[self._section] = options
        prepare_device(device)
        self.engine = ImageEngine(self._task, json.dumps(config, default=str), resource_hints())
        self.reading_order = reading_order
        self.merge_fragments = merge_fragments

    def __call__(self, source, *, reading_order=None, merge_fragments=None):
        batch = isinstance(source, (list, tuple))
        images = [_png(item) for item in (source if batch else [source])]
        predictions = self.engine.predict(
            images,
            self.reading_order if reading_order is None else reading_order,
            self.merge_fragments if merge_fragments is None else merge_fragments,
        )
        rows = [ModelResult(pred, png) for pred, png in zip(predictions, images, strict=True)]
        return rows if batch else rows[0]


class RapidLayout(_Model):
    _task, _section = "layout", "layout_config"


class RapidOCR(_Model):
    _task, _section = "ocr", "ocr_config"


class RapidTable(_Model):
    _task, _section = "table", "table_config"


class RapidFormula(_Model):
    _task, _section = "formula", "formula_config"


class RapidSeal(_Model):
    _task, _section = "seal", "ocr_config"


class RapidOrientation(_Model):
    _task, _section = "orientation", "table_config"
