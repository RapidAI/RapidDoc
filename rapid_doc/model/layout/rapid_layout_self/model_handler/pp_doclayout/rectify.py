# Copyright (c) Opendatalab / RapidAI. All rights reserved.
"""按 PP-DocLayoutV4 页级几何同步矫正 OCR 页图和版面四角点。"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import cv2
import numpy as np

__all__ = [
    "DEFAULT_CONF_THRESH",
    "DEFAULT_MIN_KEYSTONE",
    "DEFAULT_MIN_ROLL",
    "DEFAULT_MIN_SHEAR",
    "EXCLUDED_MODERATION_LABELS",
    "PageCorrection",
    "RectifiedPage",
    "build_page_homography",
    "keystone_deg",
    "plan_page_correction",
    "project_v4_rows",
    "rectify_page_image",
    "split_roll",
    "transform_points_projective",
]

DEFAULT_CONF_THRESH = 0.9
DEFAULT_MIN_ROLL = 2.0
DEFAULT_MIN_SHEAR = 2.0
DEFAULT_MIN_KEYSTONE = 2.0
_MIN_DENOM = 0.15
_MAX_TILT = 1.5
_MAX_RECTIFIED_SIDE = 4096
_ALIGNED_LAYOUT_DEG = 0.5  # 百像素内偏移不足一像素，才认为版面已端正。
_MIN_EDGE_SPAN = 0.08  # 按页宽高归一化，排除短边上少量像素偏差造成的角度噪声。
_MIN_PERSPECTIVE_DEG = 1.0  # 透视或残余偏角不足一度时，无需继续调整。
EXCLUDED_MODERATION_LABELS = frozenset(
    {"image", "chart", "header_image", "footer_image", "seal", "inline_formula"}
)
_Frame = tuple[np.ndarray, tuple[int, int], float]


class PageCorrection(NamedTuple):
    """整页联合变换，以及无法应用联合变换时仍可执行的无损直角旋转。"""

    homography: np.ndarray | None = None
    rot90_k: int = 0
    shear_dominant: bool = False  # 只有剪切达到阈值，仍执行原预测的整组变换。


class RectifiedPage(NamedTuple):
    """矫正页图、原始宽高、像素映射矩阵及矫正元数据。"""

    np_image: np.ndarray
    matrix: np.ndarray
    correction: PageCorrection
    original_size: tuple[int, int]  # (width, height)
    scale_ratio: float = 1.0

    def inverse_matrix(self) -> np.ndarray:
        """返回将矫正后像素坐标映射回原图像素坐标的 3x3 逆矩阵。"""
        return np.linalg.inv(self.matrix)


def split_roll(roll: float) -> tuple[int, float]:
    """将旋转角拆成最近的直角象限和剩余偏转角。"""
    n = int(round(float(roll) / 90.0))
    return n % 4, float(roll) - 90.0 * n


def keystone_deg(shape: Sequence[int], kx: float, ky: float) -> float:
    """按原图宽高比估计透视变换引起的最大页边倾角。"""
    h, w = shape[:2]
    if w <= 0 or h <= 0:
        return 0.0
    return math.degrees(max(math.atan(abs(kx) * h / (2.0 * w)), math.atan(abs(ky) * w / (2.0 * h))))


def _unpack(warp_params: Sequence[float]) -> tuple[float, float, float, float, float]:
    """仅提供旋转和置信度时，缺失的剪切与透视参数按零处理。"""
    roll, conf, shear, kx, ky = ([float(v) for v in warp_params] + [0.0] * 3)[:5]
    return roll, conf, shear, kx, ky


def build_page_homography(
    shape: Sequence[int],
    warp_params: Sequence[float],
    min_roll: float = 0.3,
    min_shear: float = 0.3,
    min_tilt: float = 0.005,
    max_tilt: float = _MAX_TILT,
) -> np.ndarray | None:
    """在居中的正方形画布上依次应用透视、旋转和剪切，再恢复目标宽高比。"""
    h, w = shape[:2]
    if w <= 0 or h <= 0 or len(warp_params) < 2:
        return None
    roll, _, shear, kx, ky = _unpack(warp_params)
    side = float(max(w, h))
    m = np.eye(3)
    if min_tilt <= max(abs(kx), abs(ky)) <= max_tilt:
        half = 0.5 * (abs(kx) + abs(ky))
        if 1.0 - half < _MIN_DENOM:
            factor = (1.0 - _MIN_DENOM) / half
            kx, ky = kx * factor, ky * factor
        m[2, :2] = (kx / side, ky / side)
    if abs(roll) >= min_roll:
        angle = math.radians(roll)
        c, s = math.cos(angle), math.sin(angle)
        m = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ m
    if abs(shear) >= min_shear:
        m = np.array([[1.0, math.tan(math.radians(shear)), 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]) @ m
    if np.allclose(m, np.eye(3)):
        return None

    out_w, out_h = (h, w) if split_roll(roll)[0] % 2 else (w, h)
    sq_in = np.diag([side / w, side / h, 1.0])
    sq_out = np.diag([side / out_w, side / out_h, 1.0])
    ctr = np.array([[1.0, 0.0, -side / 2], [0.0, 1.0, -side / 2], [0.0, 0.0, 1.0]])
    return np.linalg.inv(sq_out) @ np.linalg.inv(ctr) @ m @ ctr @ sq_in


def plan_page_correction(
    shape: Sequence[int],
    warp_params: Sequence[float] | None,
    *,
    conf_thresh: float = DEFAULT_CONF_THRESH,
    min_roll: float = DEFAULT_MIN_ROLL,
    min_shear: float = DEFAULT_MIN_SHEAR,
    min_keystone: float = DEFAULT_MIN_KEYSTONE,
) -> PageCorrection | None:
    """显著形变使用整组联合预测，否则只执行可信的直角旋转。"""
    if warp_params is None or len(warp_params) < 2 or not all(map(math.isfinite, warp_params)):
        return None
    roll, conf, shear, kx, ky = _unpack(warp_params)
    if not (conf_thresh <= conf <= 1.0):
        return None
    q, residual = split_roll(roll)
    strong_roll_or_tilt = abs(residual) >= min_roll or keystone_deg(shape, kx, ky) >= min_keystone
    if strong_roll_or_tilt or abs(shear) >= min_shear:
        matrix = build_page_homography(shape, warp_params, min_roll=0.0, min_shear=0.0, min_tilt=0.0)
        if matrix is not None:
            return PageCorrection(homography=matrix, rot90_k=(-q) % 4, shear_dominant=not strong_roll_or_tilt)
    return PageCorrection(rot90_k=(-q) % 4) if q else None


def transform_points_projective(points: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """批量投影末维为 xy 的点，标出分母为正且结果有限的坐标。"""
    matrix = np.asarray(matrix, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        homogeneous = np.asarray(points, dtype=np.float64) @ matrix[:, :2].T + matrix[:, 2]
        denom = homogeneous[..., 2]
        projected = homogeneous[..., :2] / denom[..., None]
    valid = (denom > 1e-6) & np.isfinite(denom) & np.isfinite(projected).all(axis=-1)
    return projected, valid


def _quad_areas(quads: np.ndarray) -> np.ndarray:
    """用鞋带公式批量计算有序四角点包围的面积。"""
    x, y = np.asarray(quads, dtype=np.float64).transpose(2, 0, 1)
    return 0.5 * np.abs((x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1)).sum(axis=1))


def _mean_axis_angle(sides: np.ndarray, weights: np.ndarray) -> float:
    """按固定权重计算各边与最近水平轴或垂直轴的平均夹角。"""
    sides = np.abs(sides)
    angles = np.arctan2(sides.min(axis=-1), sides.max(axis=-1))
    return math.degrees(float(np.average(angles, weights=weights)))


def _would_skew_aligned_layout(
    quads: np.ndarray, warped: np.ndarray, shape: Sequence[int], *, shear_dominant: bool
) -> bool:
    """只拦截把原本端正的版面拉歪的投影。按原边长加权，直角旋转不影响偏角。"""
    edges = np.roll(quads, -1, axis=1) - quads
    weights = np.linalg.norm(edges, axis=-1)

    before = _mean_axis_angle(edges, weights)
    if before > _ALIGNED_LAYOUT_DEG:
        return False
    projected = np.roll(warped, -1, axis=1) - warped
    if _mean_axis_angle(projected, weights) <= before:
        return False
    if shear_dominant:
        # 横向剪切不改变水平线方向。按直角回正后的方向筛选竖边，比较同一组长边是否变直。
        h, w = shape[:2]
        span = np.linalg.norm(edges / (w, h), axis=-1)
        vertical = (np.abs(projected[..., 1]) > np.abs(projected[..., 0])) & (span >= _MIN_EDGE_SPAN)
        if vertical.any():
            lengths = weights[vertical]
            return _mean_axis_angle(projected[vertical], lengths) >= _mean_axis_angle(edges[vertical], lengths)
    return True


def _moderate_perspective(
    shape: Sequence[int],
    matrix: np.ndarray,
    rot90_k: int,
    quads: np.ndarray,
    labels: np.ndarray,
    excluded_label_ids: Sequence[int] = (),
) -> np.ndarray | None:
    """只为已通过整页检查的透视变换选择较弱的候选，证据不足时保留原预测。"""
    h, w = shape[:2]
    if len(quads) < 2 or keystone_deg(shape, matrix[2, 0] * w, matrix[2, 1] * h) < _MIN_PERSPECTIVE_DEG:
        return None
    ignore = np.isin(labels, list(excluded_label_ids)) if len(excluded_label_ids) else np.zeros(len(labels), dtype=bool)
    quads = quads[~ignore & np.isfinite(quads).all(axis=(1, 2))]
    if len(quads) < 2:
        return None
    edges = np.roll(quads, -1, axis=1) - quads
    span = np.linalg.norm(edges / (w, h), axis=-1)
    long = span >= _MIN_EDGE_SPAN
    if not long.any():
        return None
    centers = quads[long.any(axis=1)].mean(axis=1) / (w, h)
    # 局部倾斜不能代表整页，至少需要两个相隔四分之一页的结构框。
    if len(centers) < 2 or np.ptp(centers, axis=0).max() < 0.25:
        return None
    weights = span[long]

    def projected_angle(transform: np.ndarray) -> float:
        points, valid = transform_points_projective(quads, transform)
        if not valid.all():
            return math.inf
        return _mean_axis_angle((np.roll(points, -1, axis=1) - points)[long], weights)

    full = projected_angle(matrix)
    if not math.isfinite(full) or full < _MIN_PERSPECTIVE_DEG:
        return None
    upright = build_page_homography(shape, (90 * ((-rot90_k) % 4), 1))
    half = ((np.eye(3) if upright is None else upright) + matrix) * 0.5
    best = min(_mean_axis_angle(edges[long], weights), full)
    reduced = projected_angle(half)
    if not (reduced < 0.8 * best and best - reduced > 0.1):
        return None
    if reduced >= _MIN_PERSPECTIVE_DEG:
        center = (h / 2, w / 2) if rot90_k % 2 else (w / 2, h / 2)
        affine = half - np.outer((*center, 1.0), half[2] - (0.0, 0.0, 1.0))
        linear = projected_angle(affine)
        if linear < best and reduced >= 0.8 * linear:
            return affine
    return half


def _frame_homography(
    shape: Sequence[int],
    matrix: np.ndarray,
    quads: np.ndarray | None,
    *,
    shear_dominant: bool = False,
    labels: np.ndarray | None = None,
    excluded_label_ids: Sequence[int] = (),
) -> _Frame | None:
    """按整页投影定框，复用投影后的版面框检查倾斜并补偿文字缩小。"""
    h, w = shape[:2]
    side = max(w, h)
    corners, valid = transform_points_projective(np.array([[0, 0], [w, 0], [w, h], [0, h]]), matrix)
    if not valid.all():
        return None
    lower, upper = corners.min(axis=0), corners.max(axis=0)
    raw_w, raw_h = upper - lower
    if not np.isfinite([raw_w, raw_h]).all() or min(raw_w, raw_h) < 2 or max(raw_w, raw_h) > 2.5 * side:
        return None
    scale = 1.0
    if quads is not None and len(quads):
        warped, valid = transform_points_projective(quads, matrix)
        keep = valid.all(axis=1)
        quads_kept, warped_kept = quads[keep], warped[keep]
        labels_kept = labels[keep] if labels is not None and len(labels) == len(quads) else None
        if len(quads_kept):
            src_area, dst_area = _quad_areas(quads_kept), _quad_areas(warped_kept)
            nonempty = (src_area > 0) & (dst_area > 0)
            if nonempty.any():
                check_mask = nonempty
                if labels_kept is not None and len(excluded_label_ids):
                    structural = nonempty & ~np.isin(labels_kept, list(excluded_label_ids))
                    if structural.any():
                        check_mask = structural
                if _would_skew_aligned_layout(
                    quads_kept[check_mask],
                    warped_kept[check_mask],
                    shape,
                    shear_dominant=shear_dominant,
                ):
                    return None
                ratio = float(np.median(np.sqrt(src_area[nonempty] / dst_area[nonempty])))
                if ratio > 1.05:
                    scale = min(ratio, 1.5)

    max_side = min(_MAX_RECTIFIED_SIDE, max(2400, round(side * 1.5)))
    scale = min(scale, float(max_side / max(raw_w, raw_h)))
    size = (max(2, round(raw_w * scale)), max(2, round(raw_h * scale)))
    frame = np.array([[scale, 0.0, -lower[0] * scale], [0.0, scale, -lower[1] * scale], [0.0, 0.0, 1.0]])
    return frame @ matrix, size, scale


def _select_projection(
    shape: Sequence[int],
    correction: PageCorrection,
    quads: np.ndarray | None,
    labels: np.ndarray | None,
    excluded_label_ids: Sequence[int] = (),
) -> tuple[PageCorrection, _Frame | None]:
    """完整投影和减弱候选都须通过画布与版面检查，只对最终选定的变换采样一次。"""
    matrix = correction.homography
    if matrix is None:
        return correction, None
    frame = _frame_homography(
        shape,
        matrix,
        quads,
        shear_dominant=correction.shear_dominant,
        labels=labels,
        excluded_label_ids=excluded_label_ids,
    )
    if frame is None or quads is None or labels is None:
        return correction, frame
    candidate = _moderate_perspective(
        shape, matrix, correction.rot90_k, quads, labels, excluded_label_ids=excluded_label_ids
    )
    if candidate is not None:
        alternative = _frame_homography(
            shape,
            candidate,
            quads,
            shear_dominant=correction.shear_dominant,
            labels=labels,
            excluded_label_ids=excluded_label_ids,
        )
        if alternative is not None:
            return correction._replace(homography=candidate), alternative
    return correction, frame


def rectify_page_image(
    np_image: np.ndarray,
    correction: PageCorrection,
    quads: np.ndarray | None = None,
    *,
    labels: np.ndarray | None = None,
    excluded_label_ids: Sequence[int] = (),
) -> RectifiedPage | None:
    """同步更新整页 RGB 像素与几何映射；联合变换被否决时保留可信的直角旋转。"""
    h, w = np_image.shape[:2]
    if h <= 0 or w <= 0:
        return None
    correction, frame = _select_projection(
        np_image.shape, correction, quads, labels, excluded_label_ids=excluded_label_ids
    )
    if frame is None:
        k = correction.rot90_k % 4
        if not k:
            return None
        correction = PageCorrection(rot90_k=k)
        rotations = {
            1: [[0.0, 1.0, 0.0], [-1.0, 0.0, float(w)], [0.0, 0.0, 1.0]],
            2: [[-1.0, 0.0, float(w)], [0.0, -1.0, float(h)], [0.0, 0.0, 1.0]],
            3: [[0.0, -1.0, float(h)], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        }
        matrix = np.array(rotations[k], dtype=np.float64)
        pixels = np.ascontiguousarray(np.rot90(np_image, k))
        scale_ratio = 1.0
    else:
        matrix, size, scale_ratio = frame
        shift_up = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
        shift_down = np.array([[1.0, 0.0, -0.5], [0.0, 1.0, -0.5], [0.0, 0.0, 1.0]])
        sample_matrix = shift_down @ matrix @ shift_up
        pixels = cv2.warpPerspective(
            np.ascontiguousarray(np_image),
            sample_matrix,
            size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
    return RectifiedPage(
        np_image=pixels,
        matrix=matrix,
        correction=correction,
        original_size=(w, h),
        scale_ratio=scale_ratio,
    )


def project_v4_rows(rows: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """将 V4 原始 (N, 10) 检测行的四角点投影到矫正画布，返回过滤后的行和保留掩码。"""
    if len(rows) == 0:
        return rows.copy(), np.zeros(0, dtype=bool)
    quads = rows[:, 2:].reshape(-1, 4, 2)
    warped, valid = transform_points_projective(quads, matrix)
    keep = valid.all(axis=1)
    projected = rows[keep].copy()
    projected[:, 2:] = warped[keep].reshape(-1, 8)
    return projected, keep
