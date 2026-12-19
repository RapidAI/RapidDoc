# Adapted from RapidOCR 3.10.0 for RapidDoc. See runtime/NOTICE.txt.
# Copyright (c) 2020 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from rapid_doc.model.common.image import resize_ocr_line
from rapid_doc.model.ocr.runtime.inference_engine.base import get_engine

from ..utils.utils import reorder_bidi_for_display, validate_rtl_dependency
from .typings import TextRecInput, TextRecOutput
from .utils import CTCLabelDecode



class TextRecognizer:
    def __init__(self, cfg: Dict[str, Any]):
        if str(cfg.lang_type).strip().lower() == "arabic":
            validate_rtl_dependency()

        self.session = get_engine(cfg.engine_type)(cfg)

        # onnx has inner character, other engine get or download character_dict_path
        character, character_dict_path = self.get_character_dict(cfg)

        self.postprocess_op = CTCLabelDecode(
            character=character, character_path=character_dict_path
        )

        self.rec_batch_num = cfg["rec_batch_num"]
        self.rec_image_shape = cfg["rec_img_shape"]

        self.cfg = cfg

    def get_character_dict(self, cfg):
        if self.session.have_key():
            return self.session.get_character_list(), None
        path = cfg.get("rec_keys_path")
        if not path or not Path(path).is_file():
            raise FileNotFoundError(
                "OCR model has no character metadata. Supply Rec.rec_keys_path."
            )
        return None, path

    def __call__(self, args: TextRecInput) -> TextRecOutput:
        start_time = time.perf_counter()

        img_list = [args.img] if isinstance(args.img, np.ndarray) else args.img
        from rapid_doc.model.ocr.recognition_batch import recognize_lines

        txts, scores, all_word_results, _ = recognize_lines(
            self, img_list, args.return_word_box
        )
        if str(self.cfg.lang_type).strip().lower() == "arabic":
            txts = reorder_bidi_for_display(txts)

        elapse = time.perf_counter() - start_time
        return TextRecOutput(
            img_list,
            txts,
            scores,
            all_word_results,
            elapse,
        )

    def resize_norm_img(self, img: np.ndarray, max_wh_ratio: float) -> np.ndarray:
        img_channel, img_height, img_width = self.rec_image_shape
        assert img_channel == img.shape[2]

        img_width = int(img_height * max_wh_ratio)

        return resize_ocr_line(img, img_channel, img_height, img_width)
