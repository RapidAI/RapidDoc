"""仅为单排、多个清晰竖向分隔的宽图规划折面；没有贯穿边缘或存在歧义布局时保持整页。"""

from __future__ import annotations

import numpy as np

_EDGE_CONTRAST = 28
_DEFAULT_MAX_ANALYSIS_PIXELS = 12_000_000
_DEFAULT_MAX_CANDIDATES = 256


def _clear_sides(rgb: np.ndarray, left: int, right: int) -> bool:
    """在原分辨率检查折线两侧，防止切断图片、横向表格线或跨栏文字。"""
    height = rgb.shape[0]
    margin = max(3, round(height * 0.004))
    if left - margin < 0 or right + margin > rgb.shape[1]:
        return False
    for strip in (rgb[:, left - margin : left], rgb[:, right : right + margin]):
        # 允许纹理纸张和顶底印刷边框，但主体区的笔画不能进入折线留边。
        background = np.median(strip[:, margin // 2], axis=0)
        if background.mean() < 160:
            return False
        row_colors = strip.mean(axis=1)
        ink = np.max(np.abs(row_colors - background), axis=1) > 55
        # 浅色横线与纸底色差可能较小，但穿过留边时会在相邻行形成清晰边缘。
        ink[1:] |= np.abs(np.diff(row_colors.mean(axis=1))) > _EDGE_CONTRAST
        if (
            ink.mean() > 0.06
            or ink[height // 6 : -height // 6].any()
            or np.ptp(strip.mean(axis=2), axis=1).max() > 95
        ):
            return False
    return True


def find_wide_folds(
    rgb: bytes | np.ndarray,
    width: int,
    height: int,
    *,
    max_pages: int = 128,
    max_analysis_pixels: int = _DEFAULT_MAX_ANALYSIS_PIXELS,
    max_candidates: int = _DEFAULT_MAX_CANDIDATES,
) -> tuple[int, ...] | None:
    """按高度分段统计强竖边，整组通过间距、内容和原像素检查后才允许水平切分。"""
    if width <= 0 or height <= 0 or max_pages < 3:
        return None
    rows = min(768, height, max_analysis_pixels // width)
    if rows < 100:
        return None
    pixels = np.frombuffer(rgb, dtype=np.uint8).reshape(height, width, 3)
    # 保留横向像素精度以免丢掉细虚线，纵向等距采样控制分析内存。
    sample = pixels[np.linspace(0, height - 1, rows, dtype=int)]
    gray = sample[:, :, 0] // 4 + sample[:, :, 1] // 2 + sample[:, :, 2] // 4
    edges = np.abs(np.diff(gray.astype(np.int16), axis=1)) > _EDGE_CONTRAST
    bands = np.array([band.mean(axis=0) > 0.22 for band in np.array_split(edges, 10)])
    positions = np.flatnonzero(bands.sum(axis=0) >= 7) + 1
    # 排除外框和印刷标尺；过密的规则线条通常是表格或网格。
    positions = positions[(positions > height * 0.28) & (positions < width - height * 0.28)]
    if not len(positions) or len(positions) > max_candidates:
        return None
    cuts = [0]
    for group in np.split(positions, np.flatnonzero(np.diff(positions) > height * 0.012) + 1):
        left, right = int(group[0]), int(group[-1])
        if right - left > height * 0.012 or not _clear_sides(pixels, left, right):
            continue
        cuts.append((left + right) // 2)
    if not 3 <= len(cuts) <= max_pages:
        return None
    cuts.append(width)
    spans = np.diff(cuts)
    pitch = np.median(spans[1:-1])
    # 仅首尾面允许额外的纸边；缺一条线或把版内双栏当作折面时整组放弃。
    if not 0.32 * height <= pitch <= 0.95 * height:
        return None
    if (
        np.any(np.abs(spans[1:-1] - pitch) > pitch * 0.06)
        or spans.min() < 0.85 * pitch
        or spans.max() > 1.5 * pitch
    ):
        return None
    occupied = np.zeros(rows, dtype=bool)
    for start, end in zip(cuts, cuts[1:]):
        inset = int(pitch * 0.04)
        body = edges[:, start + inset : end - inset]
        if body.size == 0 or sum(band.mean() > 0.005 for band in np.array_split(body, 5)) < 2:
            return None
        occupied |= body.any(axis=1)
    # 所有折面在同一高度大段留空，可能是上下两排拼版，不能直接按列拼成页面。
    active = np.flatnonzero(occupied)
    if len(active) == 0 or np.any(np.diff(active) > rows * 0.08):
        return None
    return tuple(cuts)
