from copy import deepcopy
from typing import List, Optional, Tuple, Union

import numpy as np

from rapid_doc.model.common.visualization import BoxVisualizer

from .layout_parsing.utils import (
    caculate_bbox_area as caculate_bbox_area,
    calculate_overlap_ratio,
)

def _get_minbox_if_overlap_by_ratio(
    bbox1: Union[List[int], Tuple[int, int, int, int]],
    bbox2: Union[List[int], Tuple[int, int, int, int]],
    ratio: float,
    smaller: bool = True,
) -> Optional[int]:
    """
    Determine if the overlap area between two bounding boxes exceeds a given ratio
    and return which one to drop (1 for bbox1, 2 for bbox2).

    Args:
        bbox1: Coordinates of the first bounding box [x_min, y_min, x_max, y_max].
        bbox2: Coordinates of the second bounding box [x_min, y_min, x_max, y_max].
        ratio: The overlap ratio threshold.
        smaller: If True, drop the smaller bounding box; otherwise, drop the larger one.

    Returns:
        Optional[int]: 1 if bbox1 should be dropped, 2 if bbox2 should be dropped, None otherwise.
    """
    area1 = caculate_bbox_area(bbox1)
    area2 = caculate_bbox_area(bbox2)
    overlap_ratio = calculate_overlap_ratio(bbox1, bbox2, mode="small")

    if overlap_ratio > ratio:
        if (area1 <= area2 and smaller) or (area1 >= area2 and not smaller):
            return 1
        else:
            return 2
    return None


def remove_overlap_blocks(
    bboxes: List[List[int]], threshold: float = 0.65, smaller: bool = True
) -> Tuple[List[List[int]], List[List[int]]]:
    """
    Remove overlapping bounding boxes based on a specified overlap ratio threshold.

    Args:
        bboxes: List of bounding boxes, each in format [x_min, y_min, x_max, y_max].
        threshold: Ratio threshold to determine significant overlap.
        smaller: If True, the smaller block in overlap is removed.

    Returns:
        Tuple[List[List[int]], List[List[int]]]:
            A tuple containing the updated list of bounding boxes and a list of dropped boxes.
    """
    dropped_indexes = set()
    bboxes = deepcopy(bboxes)
    dropped_boxes = []

    for i, bbox1 in enumerate(bboxes):
        for j in range(i + 1, len(bboxes)):
            bbox2 = bboxes[j]
            if i in dropped_indexes or j in dropped_indexes:
                continue

            drop_flag = _get_minbox_if_overlap_by_ratio(
                bbox1, bbox2, threshold, smaller=smaller
            )

            if drop_flag is not None:
                drop_index = i if drop_flag == 1 else j
                dropped_indexes.add(drop_index)

    for index in sorted(dropped_indexes, reverse=True):
        dropped_boxes.append(bboxes[index])
        del bboxes[index]

    return bboxes, dropped_boxes


class VisReadOrder(BoxVisualizer):
    @classmethod
    def draw_order(
        cls,
        image: np.ndarray,
        boxes: Optional[np.ndarray],
        order_indexes: Optional[np.ndarray],
        mask_alpha=0.3,
    ) -> Optional[np.ndarray]:
        if boxes is None or order_indexes is None:
            return None

        det_img = image.copy()

        img_height, img_width = image.shape[:2]
        font_size = min([img_height, img_width]) * 0.0006
        text_thickness = int(min([img_height, img_width]) * 0.001)

        det_img = cls.draw_masks(det_img, boxes, mask_alpha)

        for box, order_index in zip(boxes, order_indexes):
            color = cls.get_color()

            cls.draw_box(det_img, box, color)
            caption = f"{order_index}"
            cls.draw_text(det_img, caption, box, color, font_size, text_thickness)

        return det_img
