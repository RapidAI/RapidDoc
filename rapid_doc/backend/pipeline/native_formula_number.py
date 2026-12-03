"""Isolate printed equation numbers using the PDF text layer and the rendered crop."""

import math
import re

from ...utils.char_utils import full_to_half


_NUMBER = re.compile(r"\(([0-9]{1,4}(?:\.[0-9]{1,4}){0,2})\)")


def native_formula_numbers(page, image_shape):
    """Return horizontal line-edge number candidates in layout pixel coordinates."""
    if page.get("rotation") or page.get("rotate_label") in {"90", "270"}:
        return []
    page_width, page_height = page["size"]
    if min(page_width, page_height) <= 0:
        return []
    height, width = image_shape[:2]
    sx, sy = width / page_width, height / page_height
    numbers = []
    for block in page.get("blocks", ()):
        for line in block["lines"]:
            if line.get("rotation"):
                continue
            chars = [c for span in line["spans"] for c in span["chars"] if c["char"].strip()]
            text = full_to_half("".join(c["char"] for c in chars))
            if len(text) != len(chars):
                continue
            for match in _NUMBER.finditer(text):
                start, end = match.span()
                if start and end < len(chars):
                    continue
                boxes = [c["bbox"] for c in chars[start:end]]
                left = min(box[0] for box in boxes)
                top = min(box[1] for box in boxes)
                right = max(box[2] for box in boxes)
                bottom = max(box[3] for box in boxes)
                if not all(map(math.isfinite, (left, top, right, bottom))):
                    continue
                em = bottom - top
                if not 0 < right - left <= 4 * em:
                    continue
                if start and left - chars[start - 1]["bbox"][2] < 0.25 * em:
                    continue
                if end < len(chars) and chars[end]["bbox"][0] - right < 0.25 * em:
                    continue
                numbers.append((match[1], (left * sx, top * sy, right * sx, bottom * sy)))
    return numbers


def mask_native_formula_number(image, crop_box, numbers):
    """Mask only one isolated edge label, leaving formula pixels on every row intact."""
    x0, y0, x1, y1 = crop_box
    candidates = []
    for tag, (left, top, right, bottom) in numbers:
        em = bottom - top
        if (left < x0 - 2 or right > x1 + 2 or top < y0 - 2 or bottom > y1 + 2
                or min(abs(left - x0), abs(x1 - right)) > 0.5 * em
                or right - left > 0.35 * (x1 - x0)):
            continue
        candidates.append((tag, (left, top, right, bottom)))
    if len(candidates) != 1:
        return image, None

    tag, (left, top, right, bottom) = candidates[0]
    height, width = image.shape[:2]
    left, top = max(0, math.floor(left) - x0 - 1), max(0, math.floor(top) - y0 - 1)
    right, bottom = min(width, math.ceil(right) - x0 + 1), min(height, math.ceil(bottom) - y0 + 1)
    ink = image.min(axis=2) < 230
    if not ink[top:bottom, left:right].any():
        return image, None
    # Vector glyphs may be absent from the text layer. A blank perimeter
    # separates the number from the neighboring formula, including such glyphs.
    l, t = max(0, left - 2), max(0, top - 2)
    r, b = min(width, right + 2), min(height, bottom + 2)
    if (ink[t:top, l:r].any() or ink[bottom:b, l:r].any()
            or ink[top:bottom, l:left].any() or ink[top:bottom, right:r].any()):
        return image, None
    body = ink[:, right:] if left < width - right else ink[:, :left]
    if not body.any():
        return image, None
    masked = image.copy()
    masked[top:bottom, left:right] = 255
    return masked, tag


def trim_following_prose(image, crop_box, blocks, image_shape):
    """Remove a bottom-edge fragment when the following native line crosses the crop."""
    x0, y0, x1, y1 = crop_box
    height, width = image_shape[:2]
    for block in blocks:
        if block.get("type") != "text" or block.get("angle") or not block.get("lines"):
            continue
        left, top, right, bottom = block["lines"][0]["bbox"]
        if not (y0 + 0.75 * (y1 - y0) < top * height < y1 < bottom * height
                and min(x1, right * width) - max(x0, left * width) >= 0.8 * (x1 - x0)):
            continue
        row = math.floor(top * height) - y0
        ink_rows = (image.min(axis=2) < 230).any(axis=1)
        if not ink_rows[-2:].any() or ink_rows[row - 1:row + 2].any() or not ink_rows[:row].any():
            continue
        return image[:row]
    return image
