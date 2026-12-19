"""On-demand previews. All returned arrays are BGR."""

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _stack(images, horizontal=False):
    h, w = zip(*(image.shape[:2] for image in images))
    if horizontal:
        return np.hstack(
            [
                cv2.copyMakeBorder(
                    im, 0, max(h) - im.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255,) * 3
                )
                for im in images
            ]
        )
    return np.vstack(
        [
            cv2.copyMakeBorder(im, 0, 0, 0, max(w) - im.shape[1], cv2.BORDER_CONSTANT, value=(255,) * 3)
            for im in images
        ]
    )


def _fonts(size):
    font_path = (
        Path(__file__).parents[2] / "_vendor/docvortex_core/resources/fonts/DroidSansFallbackFull.ttf"
    )
    font = ImageFont.truetype(str(font_path), size)
    latin = ImageFont.load_default(size=size)
    return font, latin


def _panel(lines, width, size=20):
    font, latin = _fonts(size)
    width = max(width, 320)
    rows = []
    for text in lines:
        row, x = [], 8
        for char in text:
            face = latin if char.isascii() else font
            advance = face.getlength(char)
            if x + advance > width - 8:
                rows.append(row)
                row, x = [], 8
            row.append((char, face, x))
            x += advance
        rows.append(row)
    image = Image.new("RGB", (width, max(1, len(rows)) * (size + 9) + 16), "white")
    draw = ImageDraw.Draw(image)
    for i, row in enumerate(rows):
        for char, face, x in row:
            draw.text((x, size + 6 + i * (size + 9)), char, font=face, fill="#162b45", anchor="ls")
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def _formula(text, width):
    if text:
        try:
            from matplotlib.mathtext import math_to_image

            buf = BytesIO()
            # Map common text font directives to MathText without editing the prediction.
            import re

            math = re.sub(r"\\text(sf|rm|bf|it|tt)\s*(?=\{)", r"\\math\1", text)
            math_to_image("$" + math + "$", buf, dpi=170, format="png")
            return cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        except (ImportError, ValueError, RuntimeError):
            # MathText supports a subset of LaTeX. Preserve unsupported expressions.
            pass
    return _panel([text], width)


def _annotate(image, boxes, labels, color=(163, 98, 18), *, outside=False):
    for box, label in zip(boxes, labels):
        points = np.asarray(box, dtype=np.int32).reshape(-1, 2)
        if len(points) == 2:
            (x, y), (r, b) = points
            points = np.array([[x, y], [r, y], [r, b], [x, b]], np.int32)
        if len(points):
            cv2.polylines(image, [points], True, color, 1, cv2.LINE_AA)
            if not label:
                continue
            x, y = points.min(axis=0)
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.35 if outside else 0.45
            (w, h), _ = cv2.getTextSize(label, font, scale, 1)
            if outside and x > w + 9:
                x -= w + 9
                y = int((points[:, 1].max() + y + h + 6) / 2)

            x = max(0, min(int(x), image.shape[1] - w - 6))
            y = max(h + 6, int(y))
            cv2.rectangle(image, (x, y - h - 6), (x + w + 6, y), color, -1)
            cv2.putText(image, label, (x + 3, y - 3), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def _ocr_layout(result, show_order, show_score):
    """Reconstruct each line on its own quadrilateral, preserving page dimensions."""
    left = result.img.copy()
    right = np.full_like(left, 255)
    height, width = left.shape[:2]
    font, latin = _fonts(36)
    palette = [(163, 98, 18), (93, 115, 8), (8, 68, 153), (149, 73, 113)]
    for i, box in enumerate(result.boxes):
        quad = np.asarray(box, dtype=np.float32).reshape(-1, 2)
        if len(quad) == 2:
            (x, y), (r, b) = quad
            quad = np.float32([[x, y], [r, y], [r, b], [x, b]])
        if len(quad) != 4:
            continue
        color = palette[i % len(palette)]
        pts = quad.round().astype(np.int32)
        label = str(i + 1) if show_order else ""
        if show_score and i < len(result.scores):
            label = f"{label} {result.scores[i]:.3f}".strip()
        _annotate(left, [pts], [label], color, outside=True)
        if i >= len(result.txts) or not result.txts[i]:
            continue
        x, y = np.maximum(0, pts.min(axis=0))
        r, b = np.minimum([width, height], pts.max(axis=0) + 1)
        if r <= x or b <= y:
            continue
        w, h = np.linalg.norm(quad[1:3] - quad[:2], axis=1)
        if h > 1.5 * w:
            quad = np.roll(quad, 1, axis=0)
            w, h = h, w
        if min(w, h) < 1:
            continue
        runs = []
        offset = 0
        for char in result.txts[i]:
            face = latin if char.isascii() else font
            runs.append((char, face, offset))
            offset += face.getlength(char)
        # Scale a grayscale mask, leaving the source and exported text untouched.
        mask = Image.new("L", (max(2, int(offset) + 3), 48))
        draw = ImageDraw.Draw(mask)
        for char, face, dx in runs:
            draw.text((dx + 1, 37), char, font=face, fill=255, anchor="ls")
        line = min(float(w), mask.width * h / mask.height)
        u = (quad[1] - quad[0]) / w
        v = (quad[2] - quad[1]) / h
        origin = quad[0] - [x, y] + u * (w - line) / 2
        matrix = np.column_stack((u * line / mask.width, v * h / mask.height, origin))
        alpha = (
            cv2.warpAffine(
                np.asarray(mask), matrix, (int(r - x), int(b - y)), flags=cv2.INTER_LINEAR
            ).astype(np.float32)[..., None]
            / 255
        )
        roi = right[y:b, x:r]
        roi[:] = roi * (1 - alpha) + np.array(color, np.float32) * alpha
    return np.hstack([left, right])


def _table_preview(result, mode, show_order):
    image = result.img.copy()
    boxes = result.cell_bboxes
    if boxes is None or not len(boxes):
        return image
    logic = result.logic_points
    _annotate(image, boxes, [""] * len(boxes))
    if mode == "cells" or not show_order:
        return image

    # Draw row/column spans on a second canvas so they never cover cell text.
    grid = np.full_like(image, 255)
    for i, box in enumerate(boxes):
        label = str(i + 1)
        row = i
        if logic is not None and i < len(logic):
            row, last_row, col, last_col = map(int, logic[i])
            label = f"R{_span(row, last_row)} C{_span(col, last_col)}"
        pts = np.asarray(box).reshape(-1, 2).astype(np.int32)
        if len(pts) == 2:
            (x, y), (r, b) = pts
            pts = np.array([[x, y], [r, y], [r, b], [x, b]], np.int32)
        if not len(pts):
            continue
        cv2.fillPoly(grid, [pts], (250, 243, 232) if row % 2 == 0 else (255, 255, 255))
        cv2.polylines(grid, [pts], True, (163, 98, 18), 1, cv2.LINE_AA)
        x, y, w, h = cv2.boundingRect(pts)
        font = cv2.FONT_HERSHEY_SIMPLEX
        tw, th = cv2.getTextSize(label, font, 1, 1)[0]
        scale = min(0.62, max(0.1, (w - 6) / tw), max(0.1, (h - 6) / th))
        tw, th = cv2.getTextSize(label, font, scale, 1)[0]
        cv2.putText(
            grid,
            label,
            (x + (w - tw) // 2, y + (h + th) // 2),
            font,
            scale,
            (100, 56, 16),
            1,
            cv2.LINE_AA,
        )
    return np.hstack([image, grid])


def _span(start, end):
    return str(start) if start == end else f"{start}-{end}"


def render(result, save_path, *, mode=None, show_order=None, show_score=None):
    if mode is None:
        mode = {"ocr": "layout", "table": "cells"}.get(result.task, "list")
    if mode != "list" and (result.task, mode) not in {
        ("ocr", "layout"),
        ("table", "cells"),
        ("table", "logic"),
    }:
        raise ValueError("Invalid preview mode for this task")
    if show_order is None:
        show_order = True
    if show_score is None:
        show_score = mode == "list"

    image = result.img
    width = image.shape[1]
    if result.task == "layout":
        from ..layout.rapid_layout_self.utils.typings import RapidLayoutOutput

        preview = RapidLayoutOutput(img=image, **result.data).vis()
        if preview is None:
            preview = image.copy()
    elif result.task == "table":
        preview = _table_preview(result, mode, show_order)
    elif result.task == "ocr" and mode == "layout" and (len(result.boxes) or not len(result.txts)):
        preview = _ocr_layout(result, show_order, show_score)
    elif result.task == "orientation":
        corrected = np.ascontiguousarray(np.rot90(image, result.angle // 90))
        preview = _stack([image, corrected], horizontal=True)
        cv2.putText(
            preview,
            f"{result.angle} deg  {result.score:.3f}",
            (width + 4, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (30, 50, 200),
            2,
        )
    elif result.task == "formula":
        preview = _stack([image, _formula(result.latex, width)])
    else:
        count = max(len(result.boxes), len(result.txts))
        ids = [str(i + 1) if show_order else "" for i in range(count)]
        marked = _annotate(image.copy(), result.boxes, ids)
        lines = []
        for i, label in enumerate(ids):
            text = result.txts[i] if i < len(result.txts) else ""
            score = f"{result.scores[i]:.3f}" if show_score and i < len(result.scores) else ""
            lines.append(f"{label}  {score}  {text}")
        preview = _stack([marked, _panel(lines, width)], horizontal=True) if lines else marked
        if result.crops:
            preview = _stack([preview, *result.crops])
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ok, data = cv2.imencode(path.suffix or ".png", preview)
        if not ok:
            raise ValueError(f"Cannot encode {path}")
        path.write_bytes(data.tobytes())
    return preview
