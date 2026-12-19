from collections import Counter
import re
import time
from typing import List

import cv2
import numpy as np

from rapid_doc.model.common.model_handler import BaseModelHandler

from ...inference_engine.base import InferSession
from ...utils.typings import RapidFormulaOutput
from .post_process import PPPostProcess
from .pre_process import PPPreProcess


def _has_repetitive_output(latex: str) -> bool:
    tokens = re.findall(r"\\[A-Za-z]+|[A-Za-z0-9]+", latex)
    if len(tokens) < 128:
        return False
    if max(Counter(tokens).values()) * 3 >= len(tokens):
        return True

    # Repeated decoder fragments can contain several different tokens.
    # Count only non-overlapping occurrences of each fragment.
    width = 8
    repeats = {}
    for start in range(len(tokens) - width + 1):
        fragment = tuple(tokens[start:start + width])
        end, count = repeats.get(fragment, (0, 0))
        if start >= end:
            count += 1
            if count * width * 3 >= len(tokens):
                return True
            repeats[fragment] = (start + width, count)
    return False


def _clean_speckled_crop(image: np.ndarray) -> np.ndarray | None:
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 32:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, labels, stats, _ = cv2.connectedComponentsWithStats((gray < 135).astype(np.uint8))
    areas = stats[1:, cv2.CC_STAT_AREA]
    if np.count_nonzero(areas < 5) < 16:
        return None
    keep = stats[:, cv2.CC_STAT_AREA] >= 5
    keep[0] = False
    if not keep.any():
        return None
    # 保留深色笔画附近的浅色边缘。只有浅灰散点遍布各区才尝试去背景。
    foreground = cv2.dilate(keep[labels].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    background_ink = (gray < 220) & ~foreground
    if any(tile.mean() < 0.025 for row in np.array_split(background_ink, 3)
           for tile in np.array_split(row, 3, axis=1)):
        return None
    cleaned = image.copy()
    cleaned[~foreground] = 255
    return cleaned


def _prepare_scan(image: np.ndarray) -> np.ndarray:
    """Match Rust clean_scan. Skip small, clean, colored and faded scans."""
    h, w = image.shape[:2]
    if min(h, w) < 64 or h * w > 2_000_000 or image.ndim != 3 or image.shape[2] != 3:
        return image
    pixels = image.reshape(-1, 3)[::17]
    green = pixels[:, 1]
    if np.count_nonzero((green >= 135) & (green < 220)) * 40 < len(pixels):
        return image
    if (np.count_nonzero((pixels > 245).all(axis=1)) * 2 < len(pixels)
            or np.count_nonzero((pixels < 60).all(axis=1)) * 200 < len(pixels)):
        return image
    cleaned = _clean_speckled_crop(image)
    return image if cleaned is None else cleaned


def _recovery_crops(image: np.ndarray):
    """Only used after both the original and inset decodes lack EOS."""
    cleaned = _clean_speckled_crop(image)
    if cleaned is not None:
        return (cleaned,)
    h, w = image.shape[:2]
    if h < 32 or w < 5 * h or w * h > 2_000_000 or image.ndim != 3 or image.shape[2] != 3:
        return ()
    mid = (w + 1) // 2
    if np.all(image[:, mid - 2:mid + 2] >= 135):
        dark = image[:, :, 0] < 135
        if np.any((dark[:, :mid].sum(axis=1) > w // 4) & (dark[:, mid:].sum(axis=1) > w // 4)):
            return image[:, :mid], image[:, mid:]
    # Rust samples at fixed scale 1.5, including when the input height is odd.
    # Work in row chunks to bound temporary float64 buffers.
    result = np.empty(((3 * h + 1) // 2, w, 3), dtype=np.uint8)
    step = max(1, 65536 // w)
    for start in range(0, len(result), step):
        rows = result[start:start + step]
        pos = np.maximum((np.arange(start, start + len(rows)) + 0.5) / 1.5 - 0.5, 0)
        lo = pos.astype(np.intp)
        t = (pos - lo)[:, None, None]
        values = (1 - t) * image[lo] + t * image[np.minimum(lo + 1, h - 1)]
        rows[:] = np.floor(values + 0.5)
    return (result,)


class PPFormulaNetPlusModelHandler(BaseModelHandler):
    def __init__(self, character_dict, session: InferSession, target_size):
        self.img_size = target_size
        self.pp_preprocess = PPPreProcess(img_size=self.img_size)
        self.pp_postprocess = PPPostProcess(character_dict)

        self.session = session
        self._scan_recovery = getattr(session, "rapidformula_v1", False) is True

    def __call__(self, ori_img_list: List[np.ndarray]) -> List[RapidFormulaOutput]:
        s1 = time.perf_counter()
        if getattr(self, "_scan_recovery", False):
            rec_formula_list = self._recognize(ori_img_list, recover=True)
        else:
            rec_formula_list = self._recognize(ori_img_list)
        result_list = []
        for image, rec_formula in zip(ori_img_list, rec_formula_list):
            if _has_repetitive_output(rec_formula):
                cleaned = _clean_speckled_crop(image)
                if cleaned is not None:
                    retry = self._recognize([cleaned])[0]
                    if retry.strip() and not _has_repetitive_output(retry):
                        rec_formula = retry
            elapse = time.perf_counter() - s1
            result = RapidFormulaOutput(img=image, rec_formula=rec_formula, elapse=elapse)
            result_list.append(result)
        return result_list

    def _recover(self, image, original):
        candidates = _recovery_crops(image)
        if not candidates:
            return original
        result = [0]
        for candidate in candidates:
            ids = self.session.predict_once(self.preprocess([candidate])[0])
            if len(ids) < 3 or ids[-1] != 2 or len(result) + len(ids) > 2562:
                return original
            result.extend(ids[1:-1])
        result.append(2)
        return np.asarray(result, dtype=np.int64)

    def _recognize(self, images: List[np.ndarray], *, recover=False) -> List[str]:
        prepared = self.preprocess([_prepare_scan(x) for x in images] if recover else images)
        if len(prepared) > 1 and getattr(self.session, "unified", False) is True:
            predictions = self.session.decode_crops(prepared)
        else:
            inputs = prepared[0] if len(prepared) == 1 else np.concatenate(prepared, axis=0)
            predictions = [row.reshape(-1) for row in self.session(inputs)[0]]
        if recover:
            predictions = [self._recover(image, ids) if ids[-1] != 2 else ids
                           for image, ids in zip(images, predictions)]
        if len(predictions) > 1 and getattr(self.session, "unified", False) is True:
            # Verified sequences have different lengths. Decode each without padding.
            return [self.pp_postprocess([ids])[0] for ids in predictions]
        return self.pp_postprocess(predictions)

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        return self.pp_preprocess(image)

    def postprocess(self, preds):
        return self.pp_postprocess(preds)
