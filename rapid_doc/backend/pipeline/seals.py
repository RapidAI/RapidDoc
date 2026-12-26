# Copyright (c) Opendatalab / RapidAI. All rights reserved.
"""印章与表格重叠时的图像预处理：印章 OCR 去底字，表格识别去印色。"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ...utils.enum_class import CategoryId

_RED_EXCESS_THRESHOLD = 48


def _box_from_det(det: dict[str, Any]) -> tuple[float, float, float, float] | None:
    poly = det.get("poly")
    if poly is not None and len(poly) >= 6:
        x0, y0, x1, y1 = float(poly[0]), float(poly[1]), float(poly[4]), float(poly[5])
        if x1 > x0 and y1 > y0:
            return (x0, y0, x1, y1)
    bbox = det.get("bbox")
    if bbox is not None and len(bbox) >= 4:
        x0, y0, x1, y1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        if x1 > x0 and y1 > y0:
            return (x0, y0, x1, y1)
    return None


def _clip_int_box(
    box: Sequence[float],
    image_shape: tuple[int, int],
) -> tuple[int, int, int, int] | None:
    h, w = image_shape[:2]
    x0 = max(0, min(w, int(box[0])))
    y0 = max(0, min(h, int(box[1])))
    x1 = max(0, min(w, int(box[2])))
    y1 = max(0, min(h, int(box[3])))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _overlap_positive(a: Sequence[float], b: Sequence[float]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _red_excess(rgb: np.ndarray) -> np.ndarray:
    """有符号计算红色相对另外两个通道的优势，避免浅灰扫描底色触发。"""
    return rgb[..., 0].astype(np.int16) - np.maximum(rgb[..., 1], rgb[..., 2])


def is_red_seal(rgb: np.ndarray) -> bool:
    """整章至少有 3% 的像素明显偏红才尝试分离印色。"""
    if rgb.size == 0 or rgb.ndim != 3 or rgb.shape[2] != 3:
        return False
    return bool(np.mean(_red_excess(rgb) >= _RED_EXCESS_THRESHOLD) >= 0.03)


def prepare_seal_ocr_image(
    bgr: np.ndarray,
    seal_box: Sequence[float] | None,
    table_boxes: Sequence[Sequence[float]],
) -> np.ndarray:
    """仅对压表且有明显灰黑底字的红章去灰，始终保留整枚印章的裁剪范围。"""
    if seal_box is None or bgr.size == 0 or bgr.ndim != 3 or bgr.shape[2] != 3:
        return bgr
    if not any(_overlap_positive(seal_box, table) for table in table_boxes):
        return bgr
    if not is_red_seal(bgr[:, :, ::-1]):
        return bgr
    brightest = bgr.max(axis=2)
    dark = (brightest < 160) & ((brightest - bgr.min(axis=2)) < 24)
    # 字的笔画在横纵两个方向都有多次明暗交替，单根表线不应触发处理。
    for axis in (0, 1):
        if dark.shape[axis] < 2:
            return bgr
        transitions = np.count_nonzero(np.diff(dark, axis=axis), axis=axis)
        if np.mean(transitions >= 6) < 0.04:
            return bgr
    # 把每个像素最亮的通道提升到白色，保留通道差，灰黑底字随之变白。
    return 255 - (brightest[:, :, None] - bgr)


def collect_red_seals_for_tables(
    layout_res: Sequence[dict[str, Any]],
    rgb: np.ndarray,
) -> list[tuple[tuple[float, float, float, float], tuple[int, int, int, int]]]:
    """收集页内不压普通插图的红章及其像素框。"""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        return []
    if not any(b.get("original_label") == "seal" for b in layout_res):
        return []

    pictures: list[tuple[float, float, float, float]] = []
    seals: list[tuple[float, float, float, float]] = []
    for item in layout_res:
        box = _box_from_det(item)
        if box is None:
            continue
        if item.get("original_label") == "seal":
            seals.append(box)
        elif int(item.get("category_id", -1)) == CategoryId.ImageBody:
            pictures.append(box)

    red_stamps: list[tuple[tuple[float, float, float, float], tuple[int, int, int, int]]] = []
    for stamp in seals:
        bounds = _clip_int_box(stamp, rgb.shape[:2])
        if bounds is None or any(_overlap_positive(stamp, pic) for pic in pictures):
            continue
        left, top, right, bottom = bounds
        if is_red_seal(rgb[top:bottom, left:right]):
            red_stamps.append((stamp, bounds))
    return red_stamps


def table_seal_mask(
    table_crop_rgb: np.ndarray,
    crop_bounds: Sequence[int],
    table_box: Sequence[float],
    red_stamps: Sequence[tuple[tuple[float, float, float, float], tuple[int, int, int, int]]],
) -> np.ndarray | None:
    """为压着红章且无其他红字的表格裁图生成局部去红掩码。"""
    if not red_stamps or table_crop_rgb.size == 0 or table_crop_rgb.ndim != 3 or table_crop_rgb.shape[2] != 3:
        return None
    regions = [bounds for stamp, bounds in red_stamps if _overlap_positive(stamp, table_box)]
    if not regions:
        return None

    x0, y0, x1, y1 = (int(crop_bounds[0]), int(crop_bounds[1]), int(crop_bounds[2]), int(crop_bounds[3]))
    excess = _red_excess(table_crop_rgb)
    other_red = excess >= _RED_EXCESS_THRESHOLD
    inside = np.zeros_like(other_red)
    th, tw = table_crop_rgb.shape[:2]
    for sx, sy, ex, ey in regions:
        left = max(0, min(tw, sx - x0))
        top = max(0, min(th, sy - y0))
        right = max(0, min(tw, min(x1, ex) - x0))
        bottom = max(0, min(th, min(y1, ey) - y0))
        if right <= left or bottom <= top:
            continue
        inside[top:bottom, left:right] = True
        pad = round(max(right - left, bottom - top) * 0.05)
        other_red[max(0, top - pad) : bottom + pad, max(0, left - pad) : right + pad] = False
    if other_red.any():
        return None
    red, green, blue = np.moveaxis(table_crop_rgb, 2, 0)
    mask = inside & (excess > 0) & (red >= 224) & (np.minimum(green, blue) >= 96)
    return mask if mask.any() else None
