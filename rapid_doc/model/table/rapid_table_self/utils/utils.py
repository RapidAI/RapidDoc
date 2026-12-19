# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com
from pathlib import Path
from typing import List, Tuple, Union

import cv2
import numpy as np

from rapid_doc.model.common.utils import get_file_sha256, import_package, is_url, mkdir, read_yaml

__all__ = ['get_file_sha256', 'import_package', 'is_url', 'mkdir', 'read_yaml', 'format_ocr_results', 'save_img', 'save_txt']


def format_ocr_results(
    ocr_results: Tuple[np.ndarray, Tuple[str], Tuple[float]], img_h: int, img_w: int
) -> Tuple[np.ndarray, List[Tuple[str, float]]]:
    rec_res = list(zip(ocr_results[1], ocr_results[2]))

    bboxes = np.array(ocr_results[0])
    min_coords = bboxes[..., :2].min(axis=1)
    max_coords = bboxes[..., :2].max(axis=1)

    min_coords = np.maximum(min_coords, 0)
    max_coords = np.minimum(max_coords, [img_w, img_h])
    dt_boxes = np.hstack([min_coords, max_coords])
    return dt_boxes, rec_res


def save_img(save_path: Union[str, Path], img: np.ndarray):
    cv2.imwrite(str(save_path), img)


def save_txt(save_path: Union[str, Path], txt: str):
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(txt)
