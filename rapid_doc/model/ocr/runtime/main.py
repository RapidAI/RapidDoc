# Adapted from RapidOCR 3.10.0 for RapidDoc. See runtime/NOTICE.txt.
# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com
import copy
import threading
from functools import cached_property
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from omegaconf import DictConfig

from rapid_doc.model.common.registry import model_directory, model_path

from .ch_ppocr_det import TextDetector, TextDetOutput
from .ch_ppocr_rec import TextRecInput, TextRecognizer, TextRecOutput
from .utils.load_image import InputType, LoadImage
from .utils.log import logger
from .utils.output import RapidOCROutput
from .utils.parse_parameters import ParseParams
from .utils.process_img import (
    apply_vertical_padding,
    get_rotate_crop_image,
    map_boxes_to_original,
    map_img_to_original,
    resize_image_within_bounds,
)
from .utils.utils import filter_by_indices

root_dir = Path(__file__).resolve().parent
DEFAULT_CFG_PATH = root_dir / "config.yaml"


class RapidOCR:
    def __init__(
        self, config_path: Optional[str] = None, params: Optional[Dict[str, Any]] = None
    ):
        self.cfg = self._load_config(config_path, params)

        logger.setLevel(self.cfg.Global.log_level.upper())

        self._initialize(self.cfg)

    def _load_config(
        self, config_path: Optional[str], params: Optional[Dict[str, Any]]
    ) -> DictConfig:
        if config_path is not None and Path(config_path).exists():
            cfg = ParseParams.load(config_path)
        else:
            cfg = ParseParams.load(DEFAULT_CFG_PATH)

        if cfg.Global.get("use_cls") or (params or {}).get("Global.use_cls"):
            raise ValueError("Text-line classification was removed")
        if params:
            params = {k: v for k, v in params.items() if k != "Global.use_cls"}
            cfg = ParseParams.update_batch(cfg, params)

        for section in ("Det", "Rec"):
            task = cfg[section]
            if task.model_path or task.get("session") is not None:
                continue
            if task.get("ocr_version") or task.get("model_type") or task.get("lang_type", "ch") != "ch":
                raise ValueError(f"Custom OCR requires {section}.model_path")

        if cfg.Global.model_root_dir is None:
            cfg.Global.model_root_dir = model_directory()
        return cfg

    def _initialize(self, cfg: DictConfig):
        self.text_score = cfg.Global.text_score
        self.min_height = cfg.Global.min_height
        self.width_height_ratio = cfg.Global.width_height_ratio

        self.use_det = cfg.Global.use_det
        self.text_det = None
        self._det_model_lock = threading.Lock()

        self.use_rec = cfg.Global.use_rec
        self.text_rec = None
        self._rec_model_lock = threading.Lock()

        self.load_img = LoadImage()
        self.max_side_len = cfg.Global.max_side_len
        self.min_side_len = cfg.Global.min_side_len

        self.return_word_box = cfg.Global.return_word_box
        self.return_single_char_box = cfg.Global.return_single_char_box

        self.cfg = cfg

    def __call__(
        self,
        img_content: InputType,
        use_det: Optional[bool] = None,
        use_cls: Optional[bool] = None,
        use_rec: Optional[bool] = None,
        return_word_box: Optional[bool] = None,
        return_single_char_box: Optional[bool] = None,
        text_score: Optional[float] = None,
        box_thresh: Optional[float] = None,
        unclip_ratio: Optional[float] = None,
    ) -> Union[TextDetOutput, TextRecOutput, RapidOCROutput]:
        # Preserve the positional slot for clients that passed use_cls=False.
        if use_cls:
            raise ValueError("Text-line classification was removed")
        # Call overrides must not change the defaults of a shared/lazy engine.
        if return_word_box is None:
            return_word_box = self.return_word_box
        ori_img = self.load_img(img_content)
        img, op_record = self.preprocess_img(ori_img)
        det_res, rec_res, cropped_img_list = self.run_ocr_steps(
            img, op_record, use_det=use_det, use_rec=use_rec,
            return_word_box=return_word_box, box_thresh=box_thresh, unclip_ratio=unclip_ratio,
        )
        return self.build_final_output(
            ori_img, det_res, rec_res, cropped_img_list, op_record,
            return_word_box=return_word_box, return_single_char_box=return_single_char_box,
            text_score=text_score,
        )

    def _resolve_model(self, role, task):
        task.engine_cfg = self.cfg.EngineConfig.onnxruntime
        if task.get("session") is None and not task.model_path:
            task.model_path = str(model_path(role, self.cfg.Global.model_root_dir))

    def _load_det_model(self):
        if self.text_det is None:
            with self._det_model_lock:
                if self.text_det is None:
                    self._resolve_model("det", self.cfg.Det)
                    self.text_det = TextDetector(self.cfg.Det)
        return self.text_det

    def _load_rec_model(self):
        if self.text_rec is None:
            with self._rec_model_lock:
                if self.text_rec is None:
                    self._resolve_model("rec", self.cfg.Rec)
                    self.text_rec = TextRecognizer(self.cfg.Rec)
        return self.text_rec

    def run_ocr_steps(
        self, img: np.ndarray, op_record: Dict[str, Any], *,
        use_det=None, use_rec=None, return_word_box=None, box_thresh=None, unclip_ratio=None,
    ):
        det_res, rec_res = TextDetOutput(), TextRecOutput()
        use_det = self.use_det if use_det is None else use_det
        use_rec = self.use_rec if use_rec is None else use_rec

        if use_det:
            try:
                cropped_img_list, det_res = self.detect_and_crop(
                    img, op_record, box_thresh=box_thresh, unclip_ratio=unclip_ratio
                )
            except RapidOCRError as e:
                logger.warning(e)
                return TextDetOutput(), TextRecOutput(), []
        else:
            cropped_img_list = [img]

        if use_rec:
            try:
                rec_res = self.recognize_txt(cropped_img_list, return_word_box=return_word_box)
            except RapidOCRError as e:
                logger.warning(e)
                return det_res, TextRecOutput(), []

        return det_res, rec_res, cropped_img_list

    def build_final_output(
        self,
        ori_img: np.ndarray,
        det_res: TextDetOutput,
        rec_res: TextRecOutput,
        cropped_img_list: List[np.ndarray],
        op_record: Dict[str, Any],
        *, return_word_box=None, return_single_char_box=None, text_score=None,
    ) -> Union[TextDetOutput, TextRecOutput, RapidOCROutput]:
        ori_h, ori_w = ori_img.shape[:2]

        if det_res.boxes is not None:
            det_res.boxes = map_boxes_to_original(
                det_res.boxes, op_record, ori_h, ori_w
            )

            ratio_h = op_record["preprocess"]["ratio_h"]
            ratio_w = op_record["preprocess"]["ratio_w"]
            cropped_img_list = map_img_to_original(cropped_img_list, ratio_h, ratio_w)

        # 过滤识别结果为空的值
        if (
            rec_res.txts is not None
            and det_res.boxes is not None
            and det_res.scores is not None
        ):
            valid_ids = [i for i, v in enumerate(rec_res.txts) if v.strip()]

            det_res.boxes = filter_by_indices(det_res.boxes, valid_ids)
            det_res.scores = filter_by_indices(det_res.scores, valid_ids)

            rec_res.imgs = filter_by_indices(rec_res.imgs, valid_ids)
            rec_res.txts = filter_by_indices(rec_res.txts, valid_ids)
            rec_res.word_results = filter_by_indices(rec_res.word_results, valid_ids)
            rec_res.scores = filter_by_indices(rec_res.scores, valid_ids)

            cropped_img_list = filter_by_indices(cropped_img_list, valid_ids)

        # 无有效输出
        if det_res.boxes is None and rec_res.txts is None:
            return RapidOCROutput()

        # 仅识别结果（无检测）
        if det_res.boxes is None and rec_res.txts is not None:
            return rec_res

        # 仅检测结果（无识别）
        if det_res.boxes is not None and rec_res.txts is None:
            return det_res

        if (
            (self.return_word_box if return_word_box is None else return_word_box)
            and det_res.boxes is not None
            and all(rec_res.word_results)
        ):
            rec_res.word_results = self.calc_word_boxes(
                cropped_img_list, det_res.boxes, rec_res, return_single_char_box=return_single_char_box
            )

        ocr_res = RapidOCROutput(
            img=ori_img,
            boxes=det_res.boxes,
            txts=rec_res.txts,
            scores=rec_res.scores,
            word_results=rec_res.word_results,
            elapse_list=[det_res.elapse, None, rec_res.elapse],
        )

        ocr_res = self.filter_by_text_score(ocr_res, text_score=text_score)
        return ocr_res if len(ocr_res) > 0 else RapidOCROutput()

    @cached_property
    def cal_rec_boxes(self):
        from .cal_rec_boxes import CalRecBoxes

        return CalRecBoxes()

    def calc_word_boxes(
        self, img: List[np.ndarray], dt_boxes: np.ndarray, rec_res: TextRecOutput, *, return_single_char_box=None
    ) -> Any:
        rec_res = self.cal_rec_boxes(
            img, dt_boxes, rec_res,
            self.return_single_char_box if return_single_char_box is None else return_single_char_box,
        )

        origin_words = []
        for word_line in rec_res.word_results:
            origin_words_item = [
                (txt, score, bbox) for txt, score, bbox in word_line if bbox is not None
            ]
            if origin_words_item:
                origin_words.append(tuple(origin_words_item))
        return tuple(origin_words)

    def update_params(self, **kwargs):
        param_map = {
            "use_det": ("use_det",),
            "use_rec": ("use_rec",),
            "return_word_box": ("return_word_box",),
            "return_single_char_box": ("return_single_char_box",),
            "text_score": ("text_score",),
        }
        det_params = {"box_thresh", "unclip_ratio"}

        for key, value in kwargs.items():
            if value is None:
                continue

            if key in det_params:
                setattr(self.cfg.Det, key, value)

                if self.text_det is not None:
                    setattr(self.text_det.postprocess_op, key, value)
                continue

            path = param_map.get(key)
            if not path:
                raise ValueError(f"Unknown parameter: {key}")

            obj = self
            for attr in path[:-1]:
                obj = getattr(obj, attr)

            setattr(obj, path[-1], value)

    def preprocess_img(self, ori_img: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        if not self.cfg.Global.use_preprocess_img:
            return ori_img, {"preprocess": {"ratio_h": 1.0, "ratio_w": 1.0}}

        img, ratio_h, ratio_w = resize_image_within_bounds(
            ori_img, self.min_side_len, self.max_side_len
        )
        op_record = {"preprocess": {"ratio_h": ratio_h, "ratio_w": ratio_w}}
        return img, op_record

    def detect_and_crop(
        self, img: np.ndarray, op_record: Dict[str, Any], *, box_thresh=None, unclip_ratio=None
    ) -> Tuple[List[np.ndarray], TextDetOutput]:
        det_model = self._load_det_model()
        if box_thresh is not None or unclip_ratio is not None:
            # Share the session but isolate the postprocessor, including on first use.
            det_model = copy.copy(det_model)
            det_model.postprocess_op = copy.copy(det_model.postprocess_op)
            if box_thresh is not None:
                det_model.postprocess_op.box_thresh = box_thresh
            if unclip_ratio is not None:
                det_model.postprocess_op.unclip_ratio = unclip_ratio

        if self.cfg.Global.use_vertical_padding:
            img, op_record = apply_vertical_padding(
                img, op_record, self.width_height_ratio, self.min_height
            )
        else:
            op_record["padding_1"] = {"top": 0, "left": 0}

        det_res = det_model(img)
        if det_res.boxes is None:
            raise RapidOCRError("The text detection result is empty")

        img_crop_list = self.crop_text_regions(img, det_res.boxes)
        return img_crop_list, det_res

    def crop_text_regions(
        self, img: np.ndarray, det_boxes: np.ndarray
    ) -> List[np.ndarray]:
        img_crop_list = []
        for box in det_boxes:
            img_crop = get_rotate_crop_image(img, copy.deepcopy(box))
            img_crop_list.append(img_crop)
        return img_crop_list

    def recognize_txt(self, img: List[np.ndarray], *, return_word_box=None) -> TextRecOutput:
        rec_model = self._load_rec_model()
        rec_input = TextRecInput(
            img=img, return_word_box=self.return_word_box if return_word_box is None else return_word_box
        )

        rec_res = rec_model(rec_input)
        if rec_res.txts is None:
            raise RapidOCRError("The text recognize result is empty")

        return rec_res

    def filter_by_text_score(self, ocr_res: RapidOCROutput, *, text_score=None) -> RapidOCROutput:
        if text_score is None:
            text_score = self.text_score
        filter_boxes, filter_txts, filter_scores, filter_words = [], [], [], []
        for i, (box, txt, score) in enumerate(
            zip(ocr_res.boxes, ocr_res.txts, ocr_res.scores)
        ):
            if score < text_score:
                continue

            if ocr_res.word_results[i]:
                filter_words.append(ocr_res.word_results[i])

            filter_boxes.append(box)
            filter_txts.append(txt)
            filter_scores.append(score)

        ocr_res.boxes = np.array(filter_boxes)
        ocr_res.txts = tuple(filter_txts)
        ocr_res.scores = tuple(filter_scores)
        ocr_res.word_results = tuple(filter_words)
        return ocr_res


class RapidOCRError(Exception):
    pass


def flatten_word_results(word_results):
    if not word_results:
        return []

    flattened = []
    for word_line in word_results:
        if not word_line:
            continue

        if (
            len(word_line) == 3
            and isinstance(word_line[0], str)
            and not isinstance(word_line[2], (list, tuple, np.ndarray))
        ):
            continue

        for word_item in word_line:
            if (
                isinstance(word_item, tuple)
                and len(word_item) == 3
                and word_item[2] is not None
            ):
                flattened.append(word_item)
    return flattened
