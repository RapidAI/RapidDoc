import cv2
from loguru import logger

from rapid_doc.model.layout.rapid_layout_self import ModelType, RapidLayout, RapidLayoutInput
from rapid_doc.model.docvortex_adapter import (
    convert_docvortex_layout, docvortex_embedded_formula_diagnostics, docvortex_layout_fallback_reason,
    get_docvortex_mode, merge_docvortex_supplements, sampled_text_centers, text_coverage,
)
from rapid_doc.utils.config_reader import get_device
from rapid_doc.utils.enum_class import CategoryId
from rapid_doc.utils.boxbase import calculate_iou

ORDERED_PP_MODELS = (ModelType.PP_DOCLAYOUTV2, ModelType.PP_DOCLAYOUTV3, ModelType.PP_DOCLAYOUTV4)

class RapidLayoutModel(object):
    def __init__(self, layout_config=None):
        layout_config = layout_config or {}
        self.docvortex_mode = get_docvortex_mode(layout_config)
        self.docvortex_layout_diagnostics = layout_config.get("docvortex_layout_diagnostics", False)
        self.min_text_coverage = float(layout_config.get("docvortex_min_text_coverage", 0))
        if not 0 <= self.min_text_coverage <= 1:
            raise ValueError("docvortex_min_text_coverage must be in [0, 1]")
        self.docvortex_native_only = layout_config.get("model_type") in {
            ModelType.DOCVORTEX_RULE, "docvortex_rule",
        }
        cfg = RapidLayoutInput()

        device = get_device()
        if device.startswith('cuda'):
            device_id = int(device.split(':')[1]) if ':' in device else 0  # GPU 编号
            engine_cfg = {'use_cuda': True, "cuda_ep_cfg.device_id": device_id}
            cfg.engine_cfg = engine_cfg
        elif device.startswith('npu'):
            device_id = int(device.split(':')[1]) if ':' in device else 0  # npu 编号
            engine_cfg = {'use_cann': True, "cann_ep_cfg.device_id": device_id}
            cfg.engine_cfg = engine_cfg
            cfg.model_type = ModelType.DOCLAYOUT_DOCSTRUCTBENCH
            cfg.conf_thresh = 0.2
        # 如果传入了 layout_config，则用传入配置覆盖默认配置
        if layout_config is not None:
            if layout_config.get("model_type"):
                selected_type = layout_config.get("model_type")
                if selected_type == ModelType.DOCVORTEX_RULE or selected_type == "docvortex_rule":
                    selected_type = ModelType.PP_DOCLAYOUTV3
                cfg.model_type = ModelType(selected_type) if isinstance(selected_type, str) else selected_type
            if layout_config.get("layout_shape_mode"):
                cfg.layout_shape_mode = layout_config.get("layout_shape_mode")
            if not layout_config.get("conf_thresh"):
                if cfg.model_type == ModelType.PP_DOCLAYOUT_S:
                    # S可能存在部分漏检，自动调低阈值
                    cfg.conf_thresh = 0.2
                elif cfg.model_type == ModelType.DOCLAYOUT_DOCSTRUCTBENCH:
                    # 可能存在部分漏检，自动调低阈值
                    cfg.conf_thresh = 0.2
            # 遍历字典，把传入配置设置到 default_cfg 对象中
            for key, value in layout_config.items():
                if hasattr(cfg, key):
                    if key == "model_type" and (value == ModelType.DOCVORTEX_RULE or value == "docvortex_rule"):
                        value = ModelType.PP_DOCLAYOUTV3
                    setattr(cfg, key, ModelType(value) if key == "model_type" and isinstance(value, str) else value)
        default_ignore_labels = ["number", "footnote", "header", "header_image", "footer", "footer_image", "aside_text"]
        if self.docvortex_mode != "off":
            # Native footnotes include table notes that are part of the document content.
            default_ignore_labels.remove("footnote")
        self.markdown_ignore_labels = layout_config.get("markdown_ignore_labels", default_ignore_labels)
        self.pp_doclayout_cls_dict, self.pp_doclayout_plus_cls_dict, self.pp_doclayoutv2_cls_dict \
            = get_cls_dicts(self.markdown_ignore_labels)
        self.model_type = cfg.model_type
        self.model = None if self.docvortex_mode != "off" else RapidLayout(cfg=cfg)
        self._fallback_model = None
        self._supplement_model = None
        self._fallback_config = {**layout_config, "model_type": cfg.model_type, "docvortex_mode": "off"}
        self.doclayout_yolo_list = ['title', 'plain text', 'abandon', 'figure', 'figure_caption',
                                    'table', 'table_caption', 'table_footnote', 'isolate_formula', 'formula_caption',
                                    '10', '11', '12', 'inline_formula', 'isolated_formula', 'ocr_text']

    def predict(self, image):
        return self.batch_predict(images=[image], batch_size=1)[0]

    def batch_predict(self, images: list, batch_size: int, page_dicts: list | None = None,
                      include_formula: bool = True, include_seal: bool = True, *, orient_pages=None) -> list:
        if self.docvortex_mode != "off":
            if page_dicts is None or len(page_dicts) != len(images):
                raise ValueError("docvortex_rule requires one PDF page dictionary per image")
            results = [None] * len(images)
            candidates = {}
            fallback_indices = []
            fallback_reasons = []
            native_unavailable_indices = []
            for index, image in enumerate(images):
                page_dict = page_dicts[index] or {}
                blocks = page_dict.get("_docvortex_layout")
                if not blocks:
                    if self.docvortex_native_only:
                        results[index] = []
                        native_unavailable_indices.append(index + 1)
                        continue
                    fallback_indices.append(index)
                    fallback_reasons.append(f"page {index + 1}: empty layout")
                    continue
                layout = convert_docvortex_layout(
                    blocks, image.shape[1], image.shape[0], set(self.markdown_ignore_labels)
                )
                if page_dict.get('_docvortex_ocr'):
                    for item in layout:
                        # Preserve OCR for unreliable font mappings, including table text.
                        item.pop('html', None)
                        item.pop('native_text', None)
                reason = None if self.docvortex_native_only else docvortex_layout_fallback_reason(
                    blocks, layout, image.shape[1], image.shape[0],
                    native_char_count=len(page_dict.get("chars") or []),
                )
                if reason:
                    fallback_indices.append(index)
                    fallback_reasons.append(f"page {index + 1}: {reason}")
                    continue
                if self.docvortex_layout_diagnostics and not page_dict.get("_docvortex_ocr"):
                    page_index = page_dict.get("_source_page_index", index)
                    for finding in docvortex_embedded_formula_diagnostics(blocks):
                        logger.info(
                            "DocVortex layout diagnostic on page {}: {} display formula crops compete with "
                            "{} lines within paragraph {}",
                            page_index + 1, finding["formula_count"], finding["line_count"], finding["bbox"],
                        )
                results[index] = layout
                # Only compare prose pages. Never replace native table HTML or visual assets.
                if (self.min_text_coverage and not self.docvortex_native_only
                        and not page_dict.get("_docvortex_ocr")
                        and all(item["category_id"] in (CategoryId.Text, CategoryId.Title) for item in layout)):
                    centers = sampled_text_centers(page_dict, image.shape[1], image.shape[0])
                    if centers and (coverage := text_coverage(layout, centers)) < self.min_text_coverage:
                        candidates[index] = (centers, coverage)
                        fallback_indices.append(index)
                        fallback_reasons.append(f"page {index + 1}: native text coverage {coverage:.1%}")
            if native_unavailable_indices:
                logger.warning(
                    f"DocVortex native layout unavailable on pages {native_unavailable_indices}; "
                    "native-only mode leaves these pages without layout blocks"
                )
            if self.docvortex_mode == "rule_plus_s" and (include_formula or include_seal):
                supplement_indices = [index for index, result in enumerate(results) if result is not None]
                if supplement_indices:
                    if self._supplement_model is None:
                        self._supplement_model = RapidLayoutModel({
                            "model_type": ModelType.PP_DOCLAYOUT_S,
                            "markdown_ignore_labels": self.markdown_ignore_labels,
                            "docvortex_mode": "off",
                        })
                    supplements = self._supplement_model.batch_predict(
                        [images[index] for index in supplement_indices], batch_size
                    )
                    for index, extra in zip(supplement_indices, supplements):
                        results[index] = merge_docvortex_supplements(
                            results[index], extra,
                            include_formula=include_formula, include_seal=include_seal,
                        )
            if fallback_indices:
                logger.warning(
                    f"DocVortex layout fallback on {len(fallback_indices)} pages: "
                    f"{'; '.join(fallback_reasons)}; using configured layout model"
                )
                if self._fallback_model is None:
                    self._fallback_model = RapidLayoutModel(self._fallback_config)
                fallback = self._fallback_model.batch_predict(
                    [images[index] for index in fallback_indices], batch_size
                )
                for index, page_result in zip(fallback_indices, fallback):
                    if index in candidates:
                        centers, native = candidates[index]
                        previous = results[index]
                        if (len(page_result) > max(12, 3 * len(previous))
                                or text_coverage(page_result, centers) < native + 0.05
                                or any(item["category_id"] not in (CategoryId.Text, CategoryId.Title)
                                       for item in previous)):
                            continue
                    results[index] = page_result
            return results
        images_layout_res = []

        # from pathlib import Path
        # output_dir = Path("images")
        # output_dir.mkdir(parents=True, exist_ok=True)
        # for ii, image in enumerate(images):
        #     path = output_dir / f"{ii}.png"
        #     cv2.imwrite(str(path), image)

        orientation = {"orient_pages": orient_pages} if orient_pages is not None else {}
        all_results = self.model(img_contents=images, batch_size=batch_size, tqdm_enable=True, **orientation)
        for img_idx, results in enumerate(all_results):
            if results.quarter_turns:
                # The OCR and assembly stages consume the same upright frame as layout.
                images[img_idx] = results.img
                page_dicts[img_idx]["_layout_quarter_turns"] = results.quarter_turns
                page_dicts[img_idx]["rotate_label"] = str(results.quarter_turns * 90)
            # results.vis(r"layout_vis.png")
            layout_res = []
            boxes, scores, class_names = results.boxes, results.scores, results.class_names
            orders = results.orders if results.orders is not None else [-1] * len(boxes)
            polygon_pointses = results.polygon_points if results.polygon_points is not None else [None] * len(boxes)
            temp_results = []
            for xyxy, polygon_points, conf, cla, order in zip(boxes, polygon_pointses, scores, class_names, orders):
                # xmin, ymin, xmax, ymax = [round(float(p), 2) for p in xyxy]
                xmin, ymin, xmax, ymax = [p for p in xyxy]
                if self.model_type == ModelType.PP_DOCLAYOUT_PLUS_L:
                    category_id = self.pp_doclayout_plus_cls_dict[cla]
                elif self.model_type in ORDERED_PP_MODELS:
                    category_id = self.pp_doclayoutv2_cls_dict[cla]
                elif self.model_type == ModelType.DOCLAYOUT_DOCSTRUCTBENCH:
                    if cla == 'isolate_formula':
                        category_id = 14
                    else:
                        category_id = self.doclayout_yolo_list.index(cla)
                else:
                    category_id = self.pp_doclayout_cls_dict[cla]
                temp_results.append({
                    "category_id": category_id,
                    "original_label": cla,
                    "original_order": order,
                    "bbox": (xmin, ymin, xmax, ymax),
                    "polygon_points": polygon_points,
                    "score": round(float(conf), 3)
                })

            if self.model_type not in ORDERED_PP_MODELS:
                # 行内公式判断
                temp_results = self.check_inline_formula(temp_results)

            for item in temp_results:
                xmin, ymin, xmax, ymax = item["bbox"]
                polygon_points = item.get("polygon_points")
                if polygon_points is not None:
                    polygon_points = [
                        [float(x), float(y)]
                        for x, y in polygon_points
                    ]
                layout_res.append({
                    "category_id": item["category_id"],
                    "original_label": item["original_label"],
                    "original_order": item["original_order"],
                    "poly": [xmin, ymin, xmax, ymin, xmax, ymax, xmin, ymax],
                    "polygon_points": polygon_points,
                    "score": item["score"],
                })
            images_layout_res.append(layout_res)
        return images_layout_res

    def check_inline_formula(self, temp_results):
        """
        判断行内公式（公式框大部分被文字框包含）
        """
        for item in temp_results:
            if item["category_id"] == CategoryId.InterlineEquation_YOLO:  # 公式初始默认为行间公式
                for other in temp_results:
                    if other["category_id"] == CategoryId.Text:  # plain text
                        if is_contained(item["bbox"], other["bbox"]):
                            # 如果公式框大部分被文字框包含，则修改为行内公式
                            item["category_id"] = CategoryId.InlineEquation
                            break
        return temp_results

def is_contained(box1, box2, thresh=0.9):
    """
    如果是行内公式，必然会和周围的OCR文本框 IoU大于一定阈值
    """
    return calculate_iou(box1, box2) >= thresh


def get_cls_dicts(markdown_ignore_labels):
    """
    如果是行内公式，必然会和周围的OCR文本框 IoU大于一定阈值
    """
    # PP-DocLayout-L、PP-DocLayout-M、PP-DocLayout-S 23个常见的类别
    pp_doclayout_cls_dict = {
        "paragraph_title": CategoryId.Title,
        "image": CategoryId.ImageBody,
        "text": CategoryId.Text,
        "number": CategoryId.Text,  # Abandon
        "abstract": CategoryId.Text,
        "content": CategoryId.Text,
        "figure_title": CategoryId.Text,
        "formula": CategoryId.InterlineEquation_YOLO,
        "table": CategoryId.TableBody,
        "table_title": CategoryId.TableCaption,
        "reference": CategoryId.Text,
        "doc_title": CategoryId.Title,
        "footnote": CategoryId.Text,  # Abandon
        "header": CategoryId.Text,  # Abandon
        "algorithm": CategoryId.Text,
        "footer": CategoryId.Text,  # Abandon
        "seal": CategoryId.ImageBody,
        "chart_title": CategoryId.ImageCaption,
        "chart": CategoryId.ImageBody,
        "formula_number": CategoryId.InterlineEquationNumber_Layout,
        "header_image": CategoryId.ImageBody,  # Abandon
        "footer_image": CategoryId.ImageBody,  # Abandon
        "aside_text": CategoryId.Text,  # Abandon
    }
    pp_doclayout_cls_dict = {
        k: (CategoryId.Abandon if k in markdown_ignore_labels else v)
        for k, v in pp_doclayout_cls_dict.items()
    }

    # PP-DocLayout_plus-L 20个常见的类别
    pp_doclayout_plus_cls_dict = {
        "paragraph_title": CategoryId.Title,
        "image": CategoryId.ImageBody,
        "text": CategoryId.Text,
        "number": CategoryId.Text,  # Abandon
        "abstract": CategoryId.Text,
        "content": CategoryId.Text,
        "figure_title": CategoryId.Text,
        "formula": CategoryId.InterlineEquation_YOLO,
        "table": CategoryId.TableBody,
        "reference": CategoryId.Text,
        "doc_title": CategoryId.Title,
        "footnote": CategoryId.Text,  # Abandon
        "header": CategoryId.Text,  # Abandon
        "algorithm": CategoryId.Text,
        "footer": CategoryId.Text,  # Abandon
        "seal": CategoryId.ImageBody,
        "chart": CategoryId.ImageBody,
        "formula_number": CategoryId.InterlineEquationNumber_Layout,
        "aside_text": CategoryId.Text,  # Abandon
        "reference_content": CategoryId.Text,
    }
    pp_doclayout_plus_cls_dict = {
        k: (CategoryId.Abandon if k in markdown_ignore_labels else v)
        for k, v in pp_doclayout_plus_cls_dict.items()
    }

    # PP-DocLayoutV2 25个常见的类别
    pp_doclayoutv2_cls_dict = {
        "abstract": CategoryId.Text,
        "algorithm": CategoryId.Text,
        "aside_text": CategoryId.Text,  # Abandon
        "chart": CategoryId.ImageBody,
        "content": CategoryId.Text,
        "display_formula": CategoryId.InterlineEquation_YOLO,  # 行间公式
        "doc_title": CategoryId.Title,
        "figure_title": CategoryId.Text,
        "footer": CategoryId.Text,  # Abandon
        "footer_image": CategoryId.ImageBody,  # Abandon
        "footnote": CategoryId.Text,  # Abandon
        "formula_number": CategoryId.InterlineEquationNumber_Layout,
        "header": CategoryId.Text,
        "header_image": CategoryId.ImageBody,  # Abandon
        "image": CategoryId.ImageBody,
        "inline_formula": CategoryId.InlineEquation,  # 行内公式
        "number": CategoryId.Text,  # Abandon
        "paragraph_title": CategoryId.Title,
        "reference": CategoryId.Text,
        "reference_content": CategoryId.Text,
        "seal": CategoryId.ImageBody,
        "table": CategoryId.TableBody,
        "text": CategoryId.Text,
        "vertical_text": CategoryId.Text,
        "vision_footnote": CategoryId.Text,  # Abandon
    }
    pp_doclayoutv2_cls_dict = {
        k: (CategoryId.Abandon if k in markdown_ignore_labels else v)
        for k, v in pp_doclayoutv2_cls_dict.items()
    }

    return pp_doclayout_cls_dict, pp_doclayout_plus_cls_dict, pp_doclayoutv2_cls_dict

if __name__ == '__main__':

    # pytorch_paddle_ocr = RapidLayoutModel()
    # lay = RapidLayoutModel()
    # img = cv2.imread("C:\ocr\img\page_6.png")
    # # img = cv2.imread("D:\\file\\text-pdf\\img\\defout1.png")
    # aa = lay.batch_predict([img], 1)
    # print(aa)

    # r"C:\ocr\models\ppmodel\layout\PP-DocLayout-M\openvino\pp_doclayout_m.xml"

    cfg = RapidLayoutInput(model_type=ModelType.PP_DOCLAYOUTV2)
    # engine_cfg = {'use_cuda': True, "cuda_ep_cfg.device_id": 0, "cuda_ep_cfg.gpu_mem_limit": 2 * 1024 * 1024 * 1024,}
    # cfg.engine_cfg = engine_cfg
    model = RapidLayout(cfg=cfg)

    all_results = model(img_contents=[r"D:\file\text-pdf\images\vl1.57.png"])

    print(all_results)
    all_results[0].vis(r"layout_vis.png")
    # all_results[0].img = cv2.imread(r"D:\file\text-pdf\images\vl1.57.png")
    # img_list = all_results[0].crop()
    # for i, img in enumerate(img_list):
    #     cv2.imwrite(f"C:\ocr\img\layout_crop\img{i}.png", img)
