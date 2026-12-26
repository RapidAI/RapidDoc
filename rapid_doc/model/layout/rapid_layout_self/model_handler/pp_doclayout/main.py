import time
from typing import Any, List, Sequence, Union

import numpy as np

from rapid_doc.model.common.model_handler import BaseModelHandler

from ...inference_engine.base import InferSession
from ...utils.typings import RapidLayoutOutput, PP_DOCLAYOUT_PLUS_L_layout_merge_bboxes_mode, PP_DOCLAYOUTV2_layout_merge_bboxes_mode
from .post_process import PPPostProcess
from .pre_process import PPPreProcess
from .rectify import EXCLUDED_MODERATION_LABELS, plan_page_correction, rectify_page_image
from .v4 import decode_v4, decode_v4_projected, page_quarter_turns
from ...utils.typings import ModelType

class PPDocLayoutModelHandler(BaseModelHandler):
    def __init__(self, labels, conf_thres: Union[float, dict], iou_thres, session: InferSession,
                 model_type: ModelType, layout_shape_mode):
        layout_unclip_ratio = None
        layout_merge_bboxes_mode = None
        if model_type == ModelType.PP_DOCLAYOUT_PLUS_L:
            target_size = (800, 800)
            layout_unclip_ratio = [1.0, 1.0]
            layout_merge_bboxes_mode = PP_DOCLAYOUT_PLUS_L_layout_merge_bboxes_mode
        elif model_type in [ModelType.PP_DOCLAYOUTV2, ModelType.PP_DOCLAYOUTV3]:
            target_size = (800, 800)
            layout_unclip_ratio = [1.0, 1.0]
            layout_merge_bboxes_mode = PP_DOCLAYOUTV2_layout_merge_bboxes_mode
        elif model_type == ModelType.PP_DOCLAYOUTV4:
            target_size = (800, 800)
        elif model_type == ModelType.PP_DOCLAYOUT_S:
            target_size = (480, 480)
        else:
            target_size = (640, 640)
        self.model_type = model_type
        self.img_size = target_size
        self.layout_shape_mode = layout_shape_mode
        self.pp_preprocess = PPPreProcess(img_size=self.img_size, model_type=model_type)
        self.pp_postprocess = PPPostProcess(labels, conf_thres, iou_thres, layout_merge_bboxes_mode=layout_merge_bboxes_mode, layout_unclip_ratio=layout_unclip_ratio, scale_size=target_size)

        self.session = session

    def _infer(self, ori_img_list):
        # 1、前置处理
        if len(ori_img_list) == 0:
            raise ValueError("Expected at least one layout image")
        # Direct packing improved GPU throughput, but regressed CPU inference.
        direct = self.pp_preprocess.identity_normalization and getattr(self.session, "pack_gpu_input", False)
        if direct:
            img_inputs = np.empty((len(ori_img_list), 3, *self.img_size), dtype=np.float32)
        else:
            img_inputs = np.concatenate([self.preprocess(img) for img in ori_img_list], axis=0)
        scale_factor_inputs = []
        for index, ori_img in enumerate(ori_img_list):
            ori_img_shape = ori_img.shape[:2]
            if direct:
                self.pp_preprocess(ori_img, out=img_inputs[index:index + 1])
            scale_factor = [  # [w_scale, h_scale]
                self.img_size[0] / ori_img_shape[0],
                self.img_size[1] / ori_img_shape[1],
            ]
            scale_factor_inputs.append(scale_factor)
        scale_factor_inputs = np.array(scale_factor_inputs, np.float32)
        # 2、推理
        return self.session(img_inputs, scale_factor_inputs)

    def __call__(self, ori_img_list: List[np.ndarray], orient_pages=None) -> List[RapidLayoutOutput]:
        s1 = time.perf_counter()
        batch_preds = self._infer(ori_img_list)
        if self.model_type == ModelType.PP_DOCLAYOUTV4:
            outputs = decode_v4(
                batch_preds, ori_img_list, self.pp_postprocess.labels,
                self.pp_postprocess.conf_thres, self.layout_shape_mode,
            )
            if orient_pages is not None:
                labels = self.pp_postprocess.labels
                excluded_ids = [idx for idx, name in enumerate(labels) if name in EXCLUDED_MODERATION_LABELS]
                rows, counts = batch_preds[0], batch_preds[1]
                row_offsets = np.cumsum([0, *[int(c) for c in counts]])
                turns = []
                for i, enabled in enumerate(orient_pages):
                    if not enabled:
                        continue
                    correction = plan_page_correction(ori_img_list[i].shape, batch_preds[5][i])
                    if correction is None:
                        continue
                    if correction.homography is not None:
                        page_rows = rows[row_offsets[i]:row_offsets[i + 1]]
                        threshold = self.pp_postprocess.conf_thres
                        valid_rows = [
                            row for row in page_rows
                            if np.isfinite(row).all() and 0 <= row[0] < len(labels) and row[0] == np.floor(row[0])
                            and row[1] > (threshold.get(int(row[0]), 0.5) if isinstance(threshold, dict) else threshold)
                        ]
                        raw_quads = (
                            np.asarray([r[2:] for r in valid_rows], dtype=np.float64).reshape(-1, 4, 2)
                            if valid_rows else None
                        )
                        raw_labels = (
                            np.asarray([int(r[0]) for r in valid_rows], dtype=np.int64)
                            if valid_rows else None
                        )
                        rectified = rectify_page_image(
                            ori_img_list[i],
                            correction,
                            quads=raw_quads,
                            labels=raw_labels,
                            excluded_label_ids=excluded_ids,
                        )
                        if rectified is not None and rectified.correction.homography is not None:
                            projected = decode_v4_projected(
                                batch_preds,
                                i,
                                rectified.np_image,
                                rectified.matrix,
                                labels,
                                self.pp_postprocess.conf_thres,
                                self.layout_shape_mode,
                            )
                            if projected.boxes:
                                projected.rectify_matrix = rectified.matrix
                                projected.rectify_scale_ratio = rectified.scale_ratio
                                projected.quarter_turns = rectified.correction.rot90_k
                                outputs[i] = projected
                                continue
                        fallback_k = rectified.correction.rot90_k if rectified is not None else correction.rot90_k
                        if fallback_k:
                            turns.append((i, fallback_k))
                    elif correction.rot90_k:
                        turns.append((i, correction.rot90_k))
                if turns:
                    rotated = [np.ascontiguousarray(np.rot90(ori_img_list[i], k)) for i, k in turns]
                    corrected = decode_v4(
                        self._infer(rotated), rotated, self.pp_postprocess.labels,
                        self.pp_postprocess.conf_thres, self.layout_shape_mode,
                    )
                    for (i, k), output in zip(turns, corrected):
                        if output.boxes:
                            output.quarter_turns = k
                            outputs[i] = output
            for output in outputs:
                output.elapse = time.perf_counter() - s1
            return outputs
        # 3、后处理
        batch_outputs = self._format_output(batch_preds)
        result_list = []
        layout_shape_mode = self.layout_shape_mode
        for i, output in enumerate(batch_outputs):
            ori_img_shape = ori_img_list[i].shape[:2]
            if "masks" in output:
                masks = output["masks"]
            else:
                layout_shape_mode = "rect"
                masks = None
            datas = self.pp_postprocess(output["boxes"],[ori_img_shape[1], ori_img_shape[0]], masks, layout_shape_mode,)
            if datas is not None and len(datas) > 0:
                boxes, polygon_points, scores, class_names = zip(*[(d["coordinate"], d.get("polygon_points"), d["score"], d["label"]) for d in datas])
                orders = list(range(len(boxes))) if self.model_type in [ModelType.PP_DOCLAYOUTV2, ModelType.PP_DOCLAYOUTV3] else None
                if any(p is None for p in polygon_points):
                    polygon_points = None
            else:
                boxes, polygon_points, scores, class_names = [], [], [], []
                orders = []
            elapse = time.perf_counter() - s1
            result = RapidLayoutOutput(img=ori_img_list[i], boxes=boxes, polygon_points=polygon_points,
                                       class_names=class_names, scores=scores, orders=orders, elapse=elapse)
            result_list.append(result)
        return result_list

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        return self.pp_preprocess(image)

    def postprocess(self, ori_img_shape, img, preds):
        return self.pp_postprocess(ori_img_shape, img, preds)

    def _format_output(self, pred: Sequence[Any]) -> List[dict]:
        """
        Transform batch outputs into a list of single image output.

        Args:
            pred (Sequence[Any]): The input predictions, which can be either a list of 3 or 4 elements.
                - When len(pred) == 4, it is expected to be in the format [boxes, class_ids, scores, masks],
                  compatible with SOLOv2 output.
                - When len(pred) == 3, it is expected to be in the format [boxes, box_nums, masks],
                  compatible with Instance Segmentation output.

        Returns:
            List[dict]: A list of dictionaries, each containing either 'class_id' and 'masks' (for SOLOv2),
                or 'boxes' and 'masks' (for Instance Segmentation), or just 'boxes' if no masks are provided.
        """
        box_idx_start = 0
        pred_box = []

        if len(pred) == 4:
            # Adapt to SOLOv2
            pred_class_id = []
            pred_mask = []
            pred_class_id.append([pred[1], pred[2]])
            pred_mask.append(pred[3])
            return [
                {
                    "class_id": np.array(pred_class_id[i]),
                    "masks": np.array(pred_mask[i]),
                }
                for i in range(len(pred_class_id))
            ]

        if len(pred) == 3:
            # Adapt to Instance Segmentation
            pred_mask = []
        for idx in range(len(pred[1])):
            np_boxes_num = pred[1][idx]
            box_idx_end = box_idx_start + np_boxes_num
            np_boxes = pred[0][box_idx_start:box_idx_end]
            pred_box.append(np_boxes)
            if len(pred) == 3:
                np_masks = pred[2][box_idx_start:box_idx_end]
                pred_mask.append(np_masks)
            box_idx_start = box_idx_end

        if len(pred) == 3:
            return [
                {"boxes": np.array(pred_box[i]), "masks": np.array(pred_mask[i])}
                for i in range(len(pred_box))
            ]
        else:
            return [{"boxes": np.array(res)} for res in pred_box]
