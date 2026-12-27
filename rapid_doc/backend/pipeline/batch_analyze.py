# Copyright (c) RapidAI. All rights reserved.
"""
批量分析模块
"""
import os
import inspect
import tempfile
from typing import List, Tuple, Dict, Optional

import cv2
import numpy as np
from PIL import Image
from loguru import logger
from tqdm import tqdm

from threading import RLock
from rapid_doc.utils.inference_locks import synchronized
from rapid_doc.utils.schedule import _available_gib
from .analyze_utils import _extract_text_from_pdf, _run_ocr_det_batch, _process_single_table, _run_ocr_rec_postprocess
from .layout_recovery import (format_image_text, recover_layout_text, recover_unread_body_lines,
                              split_native_columns, disabled_region_text, apply_region_text)
from .native_formula_number import mask_native_formula_number, native_formula_numbers, trim_following_prose
from .table_formula import prepare_table_formula_crops
from .model_init import AtomModelSingleton
from .model_list import AtomicModel
from ..utils.utils import remove_layout_in_ori_images, filter_overlap_boxes, _expand_formula_crop_res
from ..._vendor.docvortex_core.foundation._text import build_tagged_formula_content
from ...model.custom import CustomBaseModel
from ...model.formula.rapid_formula_pdf import use_pdf_formula_fastpath
from ...model.formula.rapid_formula_self.model_handler.pp_formulanet_plus.main import _has_repetitive_output
from ...model.layout.rapid_layout_self import ModelType
from ...model.table.rapid_table_self.utils.typings import ModelType as TableModelType
from ...utils.bbox_utils import normalize_to_int_bbox
from ...utils.boxbase import get_rotate_image, restore_poly
from ...utils.checkbox_det_cls import checkbox_predict
from ...utils.config_reader import get_formula_enable, get_table_enable
from ...utils.enum_class import CategoryId
from ...utils.model_utils import crop_img, get_res_list_from_layout_res
from ...utils.pdf_image_tools import get_crop_np_img
from ...utils.span_pre_proc import extract_table_fill_image


def _page_arrays(pages):
    """Keep the full inference window, but let the OS evict duplicate pixels."""
    if len(pages) <= 4 or not 0 <= _available_gib() < 3:
        return [np.array(image) for image, *_ in pages]
    arrays = []
    with tempfile.TemporaryFile() as store:
        for image, *_ in pages:
            pixels = np.ascontiguousarray(image)
            offset = store.seek(0, os.SEEK_END)
            store.write(pixels)
            store.flush()
            # A mapping keeps the anonymous file alive until the last view is gone.
            mapped = np.memmap(store, dtype=pixels.dtype, mode="r+", offset=offset, shape=pixels.shape)
            arrays.append(np.asarray(mapped))
    return arrays


def _clipped_inline_formula_bounds(page, crop_bounds, limit):
    x0, y0, x1, y1 = crop_bounds
    height = y1 - y0
    if height < 16 or x1 - x0 < 2 * height:
        return None
    lx, _, rx, _ = limit
    gray = cv2.cvtColor(page[y0:y1, lx:rx], cv2.COLOR_RGB2GRAY)
    ink = np.count_nonzero(gray < 135, axis=0)
    left, right = x0 - lx, x1 - lx
    minimum = max(8, height // 4)
    clipped_left = ink[left] >= minimum
    clipped_right = ink[right - 1] >= minimum
    if clipped_left == clipped_right:
        return None
    if clipped_left:
        for edge in range(left - 1, 0, -1):
            if ink[edge] == ink[edge - 1] == 0:
                return (lx + edge, y0, x1, y1) if edge < left - 1 else None
    else:
        for edge in range(right, len(ink) - 1):
            if ink[edge] == ink[edge + 1] == 0:
                return (x0, y0, lx + edge + 1, y1) if edge > right else None
    return None


class BatchAnalyze:
    """批量分析处理器"""
    
    def __init__(
        self,
        model_manager,
        batch_ratio: int,
        formula_enable: bool,
        table_enable: bool,
        layout_config: Optional[Dict] = None,
        ocr_config: Optional[Dict] = None,
        formula_config: Optional[Dict] = None,
        table_config: Optional[Dict] = None,
        checkbox_config: Optional[Dict] = None,
        image_config: Optional[Dict] = None,
        pipeline_parallel="auto",
    ):
        self.pipeline_parallel = pipeline_parallel
        self.model_manager = model_manager
        self.image_ocr_enable = (image_config or {}).get("ocr_enable", False)
        self.batch_ratio = batch_ratio
        
        # 功能开关
        self.formula_enable = get_formula_enable(formula_enable)
        self.table_enable = get_table_enable(table_enable)
        self.checkbox_enable = checkbox_config.get("checkbox_enable", False) if checkbox_config else False
        
        # 配置项
        self.layout_config = layout_config or {}
        self.ocr_config = ocr_config or {}
        self.formula_config = formula_config or {}
        self.table_config = table_config or {}
        for name, config in (("table", self.table_config), ("formula", self.formula_config)):
            if config.get("disabled_mode", "text") not in ("text", "image", "both"):
                raise ValueError(f"{name}_config.disabled_mode must be text, image or both")
        
        # OCR 配置
        self.use_det_mode = self.ocr_config.get("use_det_mode", "auto")
        self.ocr_det_base_batch_size = self.ocr_config.get("Det.rec_batch_num", 1)
        self.seal_enable = self.ocr_config.get("seal_enable", True)
        self.use_custom_ocr = False
        
        # 版面配置
        self.layout_base_batch_size = self.layout_config.get("batch_num", 1)
        self.use_doc_orientation_classify = (str(os.getenv("USE_DOC_ORIENTATION_CLASSIFY", "false"))
                                             .strip().lower() in ("true", "1", "yes", "on"))
        if "page_rectification" in self.layout_config:
            self.page_rectification = bool(self.layout_config["page_rectification"])
        else:
            env_rectify = os.getenv("RAPIDDOC_PAGE_RECTIFICATION")
            if env_rectify is not None and env_rectify.strip() != "":
                self.page_rectification = env_rectify.strip().lower() in ("true", "1", "yes", "on")
            else:
                self.page_rectification = True
        # 公式配置
        self.formula_level = self.formula_config.get("formula_level", 0)
        self.formula_base_batch_size = self.formula_config.get("batch_num", 1)
        self.formula_bbox_expand_px = int(self.formula_config.get("bbox_expand_px", 2))
        
        # 表格配置
        self.table_image_enable = self.table_config.get("table_image_enable", True)
        self.table_extract_original_image = self.table_config.get("extract_original_image", False)
    
    def __call__(
        self,
        images_with_extra_info: List[Tuple[Image.Image, float, bool, str, dict]]
    ) -> List[List[Dict]]:
        """
        执行批量分析
        
        Args:
            images_with_extra_info: [(PIL图像, 缩放比例, ocr_enable, 语言, pdf_dict), ...]
            
        Returns:
            每页的版面检测结果列表
        """
        if not images_with_extra_info:
            return []
        
        # 初始化模型
        self.model = self.model_manager.get_model(
            lang=None,
            formula_enable=self.formula_enable,
            table_enable=self.table_enable,
            layout_config=self.layout_config,
            ocr_config=self.ocr_config,
            formula_config=self.formula_config,
            table_config=self.table_config,
        )
        atom_model_manager = AtomModelSingleton()
        if "batch_num" not in self.formula_config:
            engine = getattr(getattr(self.model, "formula_model", None), "latex_engine", None)
            if getattr(getattr(engine, "session", None), "native_cuda", False) is True:
                self.formula_base_batch_size = engine.session.decoder_worker.default_batch_size
            elif getattr(getattr(engine, "session", None), "cpu_crop_workers", 1) == 2:
                self.formula_base_batch_size = 8
        self.use_custom_ocr = isinstance(self.model.ocr_model, CustomBaseModel)
        
        # 预处理数据
        pdf_dict_list = [pdf_dict for _, _, _, _, pdf_dict in images_with_extra_info]
        np_images = _page_arrays(images_with_extra_info)
        scale_list = [scale for _, scale, _, _, _ in images_with_extra_info]

        # 图片方向矫正
        img_ori_orientation_list = []
        orient_pages = None
        if (self.page_rectification
                and self.model.layout_model.model_type == ModelType.PP_DOCLAYOUTV4
                and self.model.layout_model.docvortex_mode == "off"):
            orient_pages = [
                bool(ocr_enable and self.use_det_mode != "txt" and not page.get("chars"))
                for _, _, ocr_enable, _, page in images_with_extra_info
            ]
        elif self.use_doc_orientation_classify:
            img_orientation_cls_model = atom_model_manager.get_atom_model(
                atom_model_name=AtomicModel.ImgOrientationCls,
            )
            for i, np_img in tqdm(enumerate(np_images), total=len(np_images), desc="Orientation Predict"):
                h, w = np_img.shape[:2]
                rotate_label = img_orientation_cls_model.predict(np_img)
                if rotate_label in ["90", "270"]:
                    np_images[i] = get_rotate_image(np_img, rotate_label)
                pdf_dict_list[i]['rotate_label'] = rotate_label
                img_ori_orientation_list.append((h, w, rotate_label))

        # 1. 版面识别
        images_layout_res = self._run_layout_detection(np_images, pdf_dict_list, scale_list, orient_pages)
        if self.ocr_config.get("use_det_mode") != "ocr":
            for layout, (_, scale, ocr, _, page) in zip(images_layout_res, images_with_extra_info):
                if not ocr and "_docvortex_layout" not in page:
                    split_native_columns(page, layout, scale)
        # 2. 收集各类型检测区域
        ocr_res_all_page, table_res_all_page, formula_res_all_page = self._collect_detection_regions(
            images_layout_res, np_images, images_with_extra_info
        )
        # 3. 公式识别
        if self.formula_enable:
            if (self.table_enable and self.table_config.get('table_formula_enable', True)
                    and not isinstance(self.model.table_model, CustomBaseModel)):
                prepare_table_formula_crops(
                    formula_res_all_page, table_res_all_page, pdf_dict_list,
                    scale_list, atom_model_manager, self.table_config, self.ocr_config,
                )
        self._run_formula_and_ocr(
            formula_res_all_page, ocr_res_all_page, atom_model_manager, pdf_dict_list, scale_list
        )
        # 5. 表格识别
        if self.table_enable:
            if self._is_pdf_only_formula():
                # Keep display regions in the page layout for body fallback, but
                # let table text extraction read every unresolved cell.
                for table in table_res_all_page:
                    table["single_page_mfdetrec_res"] = [
                        item for item in table["single_page_mfdetrec_res"]
                        if (item.get("latex") or "").strip()
                    ]
            self._run_table_recognition(atom_model_manager, table_res_all_page, pdf_dict_list, scale_list)
        if not self.table_enable or not self.formula_enable or self._is_pdf_only_formula():
            self._recover_disabled_regions(ocr_res_all_page, pdf_dict_list, scale_list, atom_model_manager)
        scanned_pages, image_ocr = recover_layout_text(
            ocr_res_all_page, pdf_dict_list, scale_list, atom_model_manager, self.ocr_config,
            self.image_ocr_enable,
        )
        # 6. 后处理 OCR rec 结果
        _run_ocr_rec_postprocess(images_layout_res + [spans for _, spans in image_ocr], self.ocr_config)
        for image, spans in image_ocr:
            image["image_text"] = format_image_text(spans)
        recover_unread_body_lines(scanned_pages, _run_ocr_rec_postprocess, self.ocr_config)

        # 7. 印章识别
        if self.seal_enable:
            self._run_seal_ocr(atom_model_manager, np_images, images_layout_res)

        if img_ori_orientation_list:
            # 把旋转后图片上的矩形框，还原到原图坐标
            for index, np_img in enumerate(np_images):
                h, w, rotate_label = img_ori_orientation_list[index]
                layout_res = images_layout_res[index]
                for layout_re in layout_res:
                    layout_re["rotate_label"] = rotate_label
                    if rotate_label in ["90", "270"]:
                        layout_re["poly"] = restore_poly(layout_re["poly"], rotate_label, w, h)

        return images_layout_res
    
    @synchronized(RLock())
    def _run_layout_detection(
        self,
        np_images: List[np.ndarray],
        pdf_dict_list: List[Dict],
        scale_list: List[float],
        orient_pages=None,
    ) -> List[List[Dict]]:
        """执行版面检测"""
        kwargs = {"orient_pages": orient_pages} if orient_pages and any(orient_pages) else {}
        images_layout_res = self.model.layout_model.batch_predict(
            np_images, self.layout_base_batch_size, page_dicts=pdf_dict_list,
            include_formula=self.formula_enable, include_seal=self.seal_enable,
            **kwargs,
        )
        is_v4 = self.model.layout_model.model_type == ModelType.PP_DOCLAYOUTV4
        if is_v4:
            # Keep V4's table and text regions on the path verified by the full evaluation.
            for page_dict in pdf_dict_list:
                if '_docvortex_layout' not in page_dict:
                    page_dict["_layout_preserve_v4_regions"] = True
        images_layout_res = [
            item if '_docvortex_layout' in page_dict else filter_overlap_boxes(
                item, self.use_custom_ocr,
                preserve_edge_display_formula=self.formula_enable and is_v4,
                filter_composite_tables=not is_v4,
            )
            for item, page_dict in zip(images_layout_res, pdf_dict_list)
        ]
        # 如果是 txt 模式，移除原始图片中的版面元素
        if self.use_det_mode == 'txt':
            images_layout_res = remove_layout_in_ori_images(images_layout_res, pdf_dict_list, scale_list)
        
        # 公式等级过滤（不识别行间公式，直接作为文本识别）
        if not self.formula_enable or self.formula_level == 1:
            images_layout_res = [
                [item for item in page if item["category_id"] != CategoryId.InlineEquation]
                for page in images_layout_res
            ]
        
        return images_layout_res
    
    def _collect_detection_regions(
        self,
        images_layout_res: List[List[Dict]],
        np_images: List[np.ndarray],
        images_with_extra_info: List[Tuple]
    ) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """收集各类型检测区域"""
        ocr_res_all_page = []
        table_res_all_page = []
        formula_res_all_page = []
        table_model_type = self.table_config.get("model_type", TableModelType.LYNXTSR)
        pixel_table_crop = (
            table_model_type in (TableModelType.LYNXTSR, TableModelType.LYNXTSR.value)
            and self.table_config.get("custom_model") is None
        )
        
        for index, np_img in enumerate(np_images):
            _, page_scale, ocr_enable, _lang, pdf_page = images_with_extra_info[index]
            layout_res = images_layout_res[index]
            
            ocr_res_list, table_res_list, formula_res_list = get_res_list_from_layout_res(layout_res, np_img)
            
            # 复选框检测
            checkbox_res = []
            if self.checkbox_enable:
                checkbox_img = cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)
                checkbox_res = checkbox_predict(checkbox_img)
                for res in checkbox_res:
                    poly = [res['bbox'][0], res['bbox'][1], res['bbox'][2], res['bbox'][1],
                            res['bbox'][2], res['bbox'][3], res['bbox'][0], res['bbox'][3]]
                    layout_res.append({
                        'bbox': res['bbox'], 'poly': poly,
                        'category_id': CategoryId.CheckBox,
                        'checkbox': res['text'], 'score': 0.9
                    })

            # OCR 区域
            ocr_res_all_page.append({
                'ocr_res_list': ocr_res_list,
                'lang': _lang,
                'ocr_enable': ocr_enable,
                'np_img': np_img,
                'single_page_mfdetrec_res': formula_res_list,
                'checkbox_res': checkbox_res,
                'layout_res': layout_res,
                'page_idx': index,
            })

            # 表格区域
            if not self.table_enable:
                table_res_list = []
            red_stamps = []
            if table_res_list:
                from .seals import collect_red_seals_for_tables, table_seal_mask
                red_stamps = collect_red_seals_for_tables(layout_res, np_img)
            for table_res in table_res_list:
                if table_res.get('html'):
                    continue
                raw_table_box = [float(table_res["poly"][i]) for i in (0, 1, 4, 5)]
                bbox = raw_table_box
                if pixel_table_crop:
                    bbox = normalize_to_int_bbox([int(v) for v in bbox], image_size=np_img.shape[:2])
                    scale = 1
                else:
                    scale = 5
                    bbox = normalize_to_int_bbox([float(v) / scale for v in bbox])
                if bbox is None:
                    continue
                table_img, useful_list = get_crop_np_img(bbox, np_img, scale=scale, return_list=True)
                if red_stamps:
                    crop_bounds = (
                        int(useful_list[2]),
                        int(useful_list[3]),
                        int(useful_list[4]),
                        int(useful_list[5]),
                    )
                    mask = table_seal_mask(table_img, crop_bounds, raw_table_box, red_stamps)
                    if mask is not None:
                        table_img = table_img.copy()
                        table_img[mask] = 255
                table_res_all_page.append({
                    'table_res': table_res,
                    'lang': _lang,
                    'table_img': table_img, #矩形框/异型框的表格
                    'rect_table_img': table_img, #矩形框的表格
                    'single_page_mfdetrec_res': formula_res_list,
                    'checkbox_res': checkbox_res,
                    'useful_list': useful_list,
                    'ocr_enable': ocr_enable,
                    'page_idx': index,
                })

            # 公式区域
            if not self.formula_enable:
                continue
            numbers = []
            if (not ocr_enable
                    and any(f.get('native_display_formula') for f in formula_res_list)):
                numbers = native_formula_numbers(pdf_page, np_img.shape)
            use_pdf_formula = use_pdf_formula_fastpath(self.formula_config)
            page_rotated = bool(
                pdf_page.get('rotate_label') in ("90", "180", "270")
                or pdf_page.get('_layout_quarter_turns')
                or pdf_page.get('_layout_rectify')
            )
            for formula_res in formula_res_list:
                formula_crop_res = _expand_formula_crop_res(
                    formula_res, layout_res, np_img.shape, self.formula_bbox_expand_px
                )
                formula_img, crop_meta = crop_img(formula_crop_res, np_img)
                entry = {
                    'formula_res': formula_res,
                    'crop_bounds': crop_meta[2:6],
                    'lang': _lang,
                    'formula_img': formula_img,
                    'page_idx': index,
                }
                if use_pdf_formula:
                    entry.update(
                        pdf_page=pdf_page,
                        scale=page_scale,
                        page_image_shape=np_img.shape[:2],
                        ocr_enable=ocr_enable,
                        rotated=page_rotated,
                    )
                if (formula_res['category_id'] == CategoryId.InlineEquation
                        and self.model.layout_model.model_type == ModelType.PP_DOCLAYOUTV4):
                    entry['inline_retry_context'] = (np_img, layout_res)
                if numbers and formula_res.get('native_display_formula'):
                    masked, tag = mask_native_formula_number(formula_img, crop_meta[2:6], numbers)
                    if tag is not None:
                        masked = trim_following_prose(
                            masked, crop_meta[2:6], pdf_page.get('_docvortex_layout', ()), np_img.shape,
                        )
                        entry.update(formula_img=masked, formula_tag=tag, unmasked_formula_img=formula_img)
                formula_res_all_page.append(entry)

        return ocr_res_all_page, table_res_all_page, formula_res_all_page

    def _is_pdf_only_formula(self) -> bool:
        return (
            self.formula_enable
            and getattr(self.model.formula_model, "pdf_engine", None) is not None
            and getattr(self.model.formula_model, "latex_engine", None) is None
        )

    def _strip_unresolved_pdf_only_inline_formulas(self, pages):
        """Drop unresolved inline formulas in pure RapidFormula-PDF mode so body text/OCR reads them."""
        for page in pages:
            layout = page.get("layout_res") or []
            unresolved = {
                id(item)
                for item in layout
                if item.get("category_id") == CategoryId.InlineEquation
                and not (item.get("latex") or "").strip()
            }
            if not unresolved:
                continue
            page["layout_res"][:] = [item for item in layout if id(item) not in unresolved]
            mf = page.get("single_page_mfdetrec_res")
            if isinstance(mf, list):
                mf[:] = [item for item in mf if id(item) not in unresolved]

    def _recover_disabled_regions(self, pages, pdfs, scales, manager):
        modes = {}
        pdf_only = self._is_pdf_only_formula()
        if not self.table_enable:
            modes[CategoryId.TableBody] = self.table_config.get("disabled_mode", "text")
        if not self.formula_enable or pdf_only:
            for category in (CategoryId.InterlineEquation_Layout, CategoryId.InterlineEquation_YOLO):
                modes[category] = self.formula_config.get("disabled_mode", "text")

        # Keep each region's OCR separate from body text and never mask the formula itself.
        pending = []
        for page, pdf, scale in zip(pages, pdfs, scales):
            native = not page["ocr_enable"] and self.use_det_mode != "ocr"
            for region in disabled_region_text(
                page["layout_res"],
                modes,
                pdf,
                scale,
                native,
                skip_recognized=pdf_only,
                skip_inside_tables=pdf_only and self.table_enable,
            ):
                pending.append(dict(page, ocr_enable=True, ocr_res_list=[region], layout_res=[],
                                    single_page_mfdetrec_res=[], checkbox_res=[]))
        if not pending:
            return
        if self.use_custom_ocr:
            self._run_custom_ocr(pending)
        else:
            _run_ocr_det_batch(pending, manager, self.ocr_config)
            _run_ocr_rec_postprocess([p["layout_res"] for p in pending], self.ocr_config)
        for page in pending:
            apply_region_text(page["ocr_res_list"][0], page["layout_res"])

    def _run_formula_and_ocr(self, formulas, pages, manager, pdfs, scales):
        custom = isinstance(self.model.ocr_model, CustomBaseModel)
        parallel = self.pipeline_parallel
        if parallel == "auto":
            parallel = str(self.model.device).partition(":")[0].lower() == "cuda"

        # Inline retries can change a mask used by OCR. Only overlap independent
        # batches and join before table recognition reads the resulting LaTeX.
        if (parallel and self.formula_enable and formulas and len(pages) > 1
                and not self._is_pdf_only_formula()
                and not custom and not isinstance(self.model.formula_model, CustomBaseModel)
                and not any("inline_retry_context" in item for item in formulas)):
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=1) as pool:
                task = pool.submit(self._run_formula_recognition, formulas)
                self._run_traditional_ocr(manager, pages, pdfs, scales)
                task.result()
            return

        if self.formula_enable:
            self._run_formula_recognition(formulas)
            if self._is_pdf_only_formula():
                self._strip_unresolved_pdf_only_inline_formulas(pages)
        if custom:
            self._run_custom_ocr(pages)
        else:
            self._run_traditional_ocr(manager, pages, pdfs, scales)

    @synchronized(RLock())
    def _run_formula_recognition(self, formula_res_all_page: List[Dict]):
        """执行公式识别"""
        if not formula_res_all_page:
            return
        if (getattr(self.model.formula_model, "pdf_engine", None) is not None
                or getattr(self.model.formula_model, "pdf_pending", False) is True):
            pdf_results = self.model.formula_model.predict_pdf_entries(formula_res_all_page)
            remaining = []
            handled = 0
            for d, (latex, ok, _reason) in zip(formula_res_all_page, pdf_results):
                if ok and latex:
                    tag = d.get('formula_tag')
                    if tag and r'\tag' not in latex:
                        latex = build_tagged_formula_content(latex, tag) or latex
                    d['formula_res']['latex'] = latex
                    handled += 1
                else:
                    remaining.append(d)
            logger.info(
                f"RapidFormula-PDF handled {handled}/{len(formula_res_all_page)} formulas "
                f"(visual fallback: {len(remaining)})"
            )
            if not remaining or getattr(self.model.formula_model, "latex_engine", None) is None:
                return
            formula_res_all_page = remaining
        formula_imgs = [d['formula_img'] for d in formula_res_all_page]
        if not formula_imgs:
            return
        formula_results = self.model.formula_model.batch_predict(
            formula_imgs, batch_size=self.formula_base_batch_size
        )
        retry = []
        for d, res in zip(formula_res_all_page, formula_results):
            if res:
                if 'inline_retry_context' in d and r'\begin' not in res and _has_repetitive_output(res):
                    page, layout = d['inline_retry_context']
                    bounds = d['crop_bounds']
                    limit = _expand_formula_crop_res(
                        d['formula_res'], layout, page.shape, (bounds[3] - bounds[1]) // 2,
                    )
                    poly = limit['poly']
                    limit = (int(poly[0]), int(poly[1]), int(poly[4]), int(poly[5]))
                    if limit[0] <= bounds[0] and limit[2] >= bounds[2]:
                        expanded = _clipped_inline_formula_bounds(page, bounds, limit)
                        if expanded is not None:
                            x0, y0, x1, y1 = expanded
                            candidate, = self.model.formula_model.batch_predict(
                                [page[y0:y1, x0:x1].copy()], batch_size=1,
                            )
                            if candidate.strip() and not _has_repetitive_output(candidate):
                                res = candidate
                                original = d['formula_res']['poly']
                                x0 = x0 if x0 < bounds[0] else original[0]
                                x1 = x1 if x1 > bounds[2] else original[4]
                                y0, y1 = original[1], original[5]
                                d['formula_res'].update(
                                    poly=[x0, y0, x1, y0, x1, y1, x0, y1], bbox=[x0, y0, x1, y1],
                                )
                                d['formula_res'].pop('polygon_points', None)
                tag = d.get('formula_tag')
                if tag and r'\tag' not in res:
                    res = build_tagged_formula_content(res, tag) or res
                d['formula_res']['latex'] = res
            elif 'unmasked_formula_img' in d:
                retry.append(d)
            else:
                logger.warning('latex recognition processing fails')
        if retry:
            results = self.model.formula_model.batch_predict(
                [d['unmasked_formula_img'] for d in retry], batch_size=self.formula_base_batch_size,
            )
            for d, res in zip(retry, results):
                if res:
                    d['formula_res']['latex'] = res
                else:
                    logger.warning('latex recognition processing fails')

    def _run_custom_ocr(self, ocr_res_all_page: List[Dict]):
        """
        使用 VL 模型进行 OCR 识别

        VL OCR 直接识别整个文本区域，返回多行文本，不产生单行 span
        """
        # 收集所有需要 OCR 的区域
        all_ocr_regions = []

        for ocr_res_dict in ocr_res_all_page:
            for res in ocr_res_dict['ocr_res_list']:
                # 裁剪图像
                new_image, useful_list = crop_img(res, ocr_res_dict['np_img'])
                bgr_image = cv2.cvtColor(new_image, cv2.COLOR_RGB2BGR)

                all_ocr_regions.append({
                    'image': bgr_image,
                    'res': res,
                    'layout_res': ocr_res_dict['layout_res'],
                    'useful_list': useful_list,
                })

        if not all_ocr_regions:
            return

        # 批量 VL OCR
        images = [r['image'] for r in all_ocr_regions]
        ocr_texts = self.model.ocr_model.batch_predict(
            images, batch_size=self.ocr_det_base_batch_size
        )

        # 将结果填充到 layout_res
        for region, text in zip(all_ocr_regions, ocr_texts):
            res = region['res']

            # 构建 VL OCR 结果，使用特殊的 category_id 标识
            vl_ocr_result = {
                'poly': res['poly'],
                'category_id': CategoryId.OcrText,
                'score': 0.95,  # VL 模型置信度较高
                'text': text.strip() if text else '',
                'vl_ocr': True,  # 标识这是 VL OCR 结果
                'original_label': res.get('original_label'),
                'original_order': res.get('original_order'),
                'polygon_points': res.get('polygon_points'),
            }

            region['layout_res'].append(vl_ocr_result)

    def _run_traditional_ocr(
        self,
        atom_model_manager,
        ocr_res_all_page: List[Dict],
        pdf_dict_list: List[Dict],
        scale_list: List[float],
    ):
        """传统 OCR 处理流程 (det + rec)"""

        # PDF 文本提取模式
        if self.use_det_mode != 'ocr':
            _extract_text_from_pdf(
                ocr_res_all_page, pdf_dict_list, scale_list,
                recover_missing_rows=self.use_det_mode == 'auto',
            )

        # OCR 检测处理
        # With single-image detection, release crops early without changing any
        # detector input, recognition batch, or cross-page postprocessing window.
        if (len(ocr_res_all_page) > 4 and self.ocr_det_base_batch_size == 1
                and 0 <= _available_gib() < 3):
            for start in range(0, len(ocr_res_all_page), 4):
                _run_ocr_det_batch(ocr_res_all_page[start:start + 4], atom_model_manager, self.ocr_config)
        else:
            _run_ocr_det_batch(ocr_res_all_page, atom_model_manager, self.ocr_config)

    @synchronized(RLock())
    def _run_table_recognition(
        self,
        atom_model_manager,
        table_res_all_page: List[Dict],
        pdf_dict_list: List[Dict],
        scale_list: List[float]
    ):
        """执行表格识别"""
        if isinstance(self.model.table_model, CustomBaseModel):
            table_imgs = []
            fill_image_res_list = []
            for table_res_dict in table_res_all_page:
                page_idx = table_res_dict['page_idx']
                page_dict = pdf_dict_list[page_idx]
                scale = scale_list[page_idx]
                fill_image_res = []
                if self.table_image_enable:
                    fill_image_res = extract_table_fill_image(
                        page_dict, table_res_dict, scale, self.table_extract_original_image
                    )
                table_imgs.append(table_res_dict["table_img"])
                fill_image_res_list.append(fill_image_res)

            if table_imgs:
                table_results = self.model.table_model.batch_predict(
                    table_imgs, fill_image_res_list=fill_image_res_list
                )
                for table_res_dict, table_result in zip(table_res_all_page, table_results):
                    table_res_dict['table_res'].pop('layout_image_list', None)
                    if table_result:
                        table_res_dict['table_res']['html'] = table_result
        else:
            # 传统模式表格识别
            self._run_traditional_table_recognition(atom_model_manager, table_res_all_page, pdf_dict_list, scale_list)

    def _run_traditional_table_recognition(
        self,
        atom_model_manager,
        table_res_all_page: List[Dict],
        pdf_dict_list: List[Dict],
        scale_list: List[float]
    ):
        """传统表格识别处理"""
        table_res_grouped = {}
        for x in table_res_all_page:
            table_res_grouped.setdefault(x["page_idx"], []).append(x)

        total_tables = sum(len(tables) for tables in table_res_grouped.values())

        with tqdm(total=total_tables, desc="Table Predict") as pbar:
            for page_idx, table_list in table_res_grouped.items():
                page_dict = pdf_dict_list[page_idx]
                scale = scale_list[page_idx]

                for table_res_dict in table_list:
                    table_res_dict["table_img"] = table_res_dict["rect_table_img"]
                    _process_single_table(
                        table_res_dict, page_dict, scale, atom_model_manager,
                        self.table_config,
                        self.ocr_config,
                    )
                    pbar.update(1)


    @synchronized(RLock())
    def _run_seal_ocr(
        self,
        atom_model_manager,
        np_images,
        images_layout_res,
    ):
        """印章 处理流程"""
        from .seals import _box_from_det, prepare_seal_ocr_image

        seal_ocr_items = []
        for index, np_img in enumerate(np_images):
            layout_res = images_layout_res[index]
            table_boxes = [
                box
                for item in layout_res
                if int(item.get("category_id", -1)) == CategoryId.TableBody
                and (box := _box_from_det(item)) is not None
            ]
            for layout_re in layout_res:
                if 'seal' == layout_re.get("original_label"):
                    seal_img, _ = crop_img(layout_re, np_img)
                    seal_crop_bgr = cv2.cvtColor(seal_img, cv2.COLOR_RGB2BGR)
                    if table_boxes:
                        seal_crop_bgr = prepare_seal_ocr_image(
                            seal_crop_bgr, _box_from_det(layout_re), table_boxes
                        )
                    seal_ocr_items.append((seal_crop_bgr, layout_re))

        if not seal_ocr_items:
            return

        seal_ocr_model = None
        for seal_crop_bgr, layout_re in tqdm(seal_ocr_items, desc="Seal Predict"):
            if (isinstance(self.model.ocr_model, CustomBaseModel)
                    and 'is_seal' in inspect.signature(self.model.ocr_model.batch_predict).parameters):
                seal_texts = self.model.ocr_model.batch_predict([seal_crop_bgr], is_seal=True)
                seal_texts = seal_texts[0].split('\n')
            else:
                if seal_ocr_model is None:
                    seal_ocr_model = atom_model_manager.get_atom_model(
                        atom_model_name=AtomicModel.OCR,
                        is_seal=True,
                    )
                seal_ocr_res = seal_ocr_model.ocr(seal_crop_bgr, det=True, rec=True)[0]
                if not seal_ocr_res:
                    continue
                seal_texts = []
                for seal_item in seal_ocr_res:
                    if not seal_item or len(seal_item) != 2:
                        continue
                    rec_result = seal_item[1]
                    if not rec_result or len(rec_result) < 1:
                        continue
                    rec_text = rec_result[0]
                    if rec_text:
                        seal_texts.append(rec_text)
            layout_re["text"] = seal_texts
