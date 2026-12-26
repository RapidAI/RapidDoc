# Copyright (c) RapidAI. All rights reserved.
"""
模型输出转换为中间 JSON 格式
"""
import os
import re
from contextlib import nullcontext
from loguru import logger
from tqdm import tqdm
from rapid_doc.backend.utils.html_image_utils import replace_inline_base64_img_src

from rapid_doc.backend.utils.utils import cross_page_table_merge
from rapid_doc.model.custom import CustomBaseModel
from rapid_doc.utils.char_utils import full_to_half
from rapid_doc.utils.config_reader import get_formula_enable
from rapid_doc.backend.pipeline.model_init import AtomModelSingleton
from rapid_doc.backend.pipeline.para_split import para_split
from rapid_doc.backend.pipeline.page_orientation import (
    rectified_page,
    restore_page_coordinates,
    restore_rectified_coordinates,
    upright_page,
)
from rapid_doc.utils.block_pre_proc import prepare_block_bboxes, process_groups
from rapid_doc.utils.block_sort import sort_blocks_by_bbox
from rapid_doc.utils.cut_image import cut_image_batch
from rapid_doc.utils.enum_class import BlockType, CategoryId, ContentType
from rapid_doc.backend.pipeline.pipeline_magic_model import MagicModel
from rapid_doc.backend.pipeline.layout_recovery import filter_table_captions
from rapid_doc.utils.ocr_utils import OcrConfidence
from rapid_doc.utils.pdf_image_tools import save_table_fill_image
from rapid_doc.utils.span_block_fix import fill_spans_in_blocks, fix_discarded_block, fix_block_spans
from rapid_doc.utils.span_pre_proc import (
    remove_outside_spans, remove_overlaps_low_confidence_spans,
    remove_overlaps_min_spans, txt_spans_extract
)
from rapid_doc.version import __version__
from rapid_doc.utils.hash_utils import bytes_md5


def page_model_info_to_page_info(
    page_model_info,
    image_dict,
    page_dict,
    image_writer,
    page_index,
    ocr_enable=False,
    formula_enabled=True,
    image_config=None,
    use_vl_ocr=False
):
    """
    将单页模型输出转换为页面信息
    
    Args:
        page_model_info: 模型输出信息
        image_dict: 图像字典
        page_dict: PDF 页面字典
        image_writer: 图像写入器
        page_index: 页面索引
        ocr_enable: 是否启用 OCR
        formula_enabled: 是否启用公式识别
        image_config: 图像配置
        use_vl_ocr: 是否使用 VL OCR 模式
        
    Returns:
        页面信息字典
    """
    scale = image_dict["scale"]
    page_pil_img = image_dict["img_pil"]
    page_img_md5 = None
    page_w, page_h = map(int, page_dict['size'])

    # 原生表格的单元格图片与普通 PDF 图片使用同一输出目录。
    for item in page_model_info['layout_dets']:
        markup = item.get('html', '')
        if 'data:image/' in markup:
            image_dir = os.path.basename(str(getattr(image_writer, '_parent_dir', 'images')))
            item['html'] = replace_inline_base64_img_src(
                markup, image_writer, page_index, image_path_prefix=f'{image_dir}/' if image_dir else '')
    
    magic_model = MagicModel(page_model_info, scale)
    unassigned_text = [
        {"text": item["text"], "bbox": item["bbox"], "score": item["score"]}
        for item in page_model_info["layout_dets"]
        if item.get("unassigned_text") and item["category_id"] == CategoryId.OcrText
        and item.get("text", "").strip()
    ]
    
    # 图像配置
    extract_original_image = image_config.get("extract_original_image", False) if image_config else False
    extract_original_image_iou_thresh = image_config.get("extract_original_image_iou_thresh", 0.9) if image_config else 0.9
    
    # 保存表格里的图片
    if image_writer and page_dict.get('table_fill_image_list'):
        page_img_md5 = bytes_md5(page_pil_img.tobytes())
        save_table_fill_image(
            page_model_info['layout_dets'], page_dict['table_fill_image_list'],
            page_img_md5, page_index, image_writer
        )
    
    # 获取各类区块信息
    discarded_blocks = magic_model.get_discarded()
    text_blocks = magic_model.get_text_blocks()
    title_blocks = magic_model.get_title_blocks()
    inline_equations, interline_equations, interline_equation_blocks = magic_model.get_equations()
    formula_number_blocks = magic_model.get_formula_numbers()
    
    img_groups = magic_model.get_imgs()
    table_groups = magic_model.get_tables()
    
    # 对 image 和 table 的区块分组
    img_body_blocks, img_caption_blocks, img_footnote_blocks, maybe_text_image_blocks = process_groups(
        img_groups, 'image_body', 'image_caption_list', 'image_footnote_list'
    )
    
    table_body_blocks, table_caption_blocks, table_footnote_blocks, _ = process_groups(
        table_groups, 'table_body', 'table_caption_list', 'table_footnote_list'
    )
    
    # 获取所有 spans 信息
    spans = magic_model.get_all_spans()
    
    # 获取 VL OCR spans (如果启用)
    vl_ocr_spans = []
    if use_vl_ocr:
        vl_ocr_spans = magic_model.get_vl_ocr_spans()
    
    # 处理可能是文本块的图像
    if maybe_text_image_blocks:
        for block in maybe_text_image_blocks:
            img_body_blocks.append(block)
    
    # 处理行间公式
    if formula_enabled:
        interline_equation_blocks = []
    
    if interline_equation_blocks:
        for block in interline_equation_blocks:
            spans.append({
                "type": ContentType.INTERLINE_EQUATION,
                'score': block['score'],
                "bbox": block['bbox'],
                "content": "",
                **{k: block[k] for k in ("disabled_mode", "fallback_text") if block.get(k)},
            })
    
    # 准备所有区块的 bbox
    if interline_equation_blocks:
        all_bboxes, all_discarded_blocks, footnote_blocks = prepare_block_bboxes(
            img_body_blocks, img_caption_blocks, img_footnote_blocks,
            table_body_blocks, table_caption_blocks, table_footnote_blocks,
            discarded_blocks, text_blocks, title_blocks,
            interline_equation_blocks, page_w, page_h,
            formula_number_blocks=formula_number_blocks,
        )
    else:
        all_bboxes, all_discarded_blocks, footnote_blocks = prepare_block_bboxes(
            img_body_blocks, img_caption_blocks, img_footnote_blocks,
            table_body_blocks, table_caption_blocks, table_footnote_blocks,
            discarded_blocks, text_blocks, title_blocks,
            interline_equations, page_w, page_h,
            formula_number_blocks=formula_number_blocks,
        )
    
    # 过滤 spans
    spans = remove_outside_spans(spans, all_bboxes, all_discarded_blocks)
    spans, _ = remove_overlaps_low_confidence_spans(spans)
    table_checks = {}
    spans, _ = remove_overlaps_min_spans(
        spans, blocks=all_bboxes, page_area=page_w * page_h, table_checks=table_checks
    )
    
    # 根据 OCR 模式处理 spans
    if use_vl_ocr:
        # VL OCR 模式: 直接使用 VL OCR 的文本结果
        spans = _process_vl_ocr_spans(spans, vl_ocr_spans, all_bboxes, all_discarded_blocks)
    elif not ocr_enable:
        # 传统模式: 使用 PDF 文本提取
        spans = txt_spans_extract(
            page_dict, spans, page_pil_img, scale, all_bboxes, all_discarded_blocks
        )
    
    spans = filter_table_captions(spans, table_checks)
    # 处理 discarded blocks
    discarded_block_with_spans, spans = fill_spans_in_blocks(all_discarded_blocks, spans, 0.4)
    fix_discarded_blocks = fix_discarded_block(discarded_block_with_spans)
    
    # 检查是否有有效的 bbox
    if not all_bboxes and not fix_discarded_blocks and not unassigned_text:
        return None
    
    # 对 image/table/interline_equation 截图
    crops = [s for s in spans
             if s['type'] in (ContentType.IMAGE, ContentType.TABLE, ContentType.INTERLINE_EQUATION)
             and not (s.get('disabled_mode') == 'text' and (s.get('text_fallback') or s.get('fallback_text')))]
    if crops:
        if image_writer and page_img_md5 is None:
            page_img_md5 = bytes_md5(page_pil_img.tobytes())
        cut_image_batch(
            crops, page_dict['ori_image_list'], extract_original_image,
            extract_original_image_iou_thresh, page_pil_img, page_img_md5,
            page_index, image_writer, scale,
        )
    
    # span 填充进 block
    block_with_spans, spans = fill_spans_in_blocks(all_bboxes, spans, 0.5)
    
    # 对 block 进行 fix 操作
    fix_blocks = fix_block_spans(block_with_spans)
    
    # 对 block 进行排序
    sorted_blocks = sort_blocks_by_bbox(fix_blocks, page_w, page_h, footnote_blocks, page_pil_img)
    
    # 构造 page_info
    page_info = make_page_info_dict(sorted_blocks, page_index, page_w, page_h, fix_discarded_blocks)
    if unassigned_text:
        page_info["unassigned_text"] = unassigned_text
    
    return page_info


def _process_vl_ocr_spans(spans, vl_ocr_spans, all_bboxes, all_discarded_blocks):
    """
    处理 VL OCR spans
    
    VL OCR 模式下，文本区域直接返回多行文本，
    将其作为整体 span 处理，保留区域级别的 bbox
    
    Args:
        spans: 原始 spans 列表
        vl_ocr_spans: VL OCR 识别的 spans
        all_bboxes: 所有区块 bbox
        all_discarded_blocks: 废弃区块
        
    Returns:
        处理后的 spans 列表
    """
    # 将 VL OCR spans 合并到普通 spans 中
    for vl_span in vl_ocr_spans:
        # VL OCR 的 span 已经包含完整的文本内容
        # 不需要进一步的 char 级别填充
        vl_span['score'] = vl_span.get('score', 0.95)
        vl_span['type'] = ContentType.TEXT
        spans.append(vl_span)
    
    return spans


def _extract_text_from_block(block):
    text_parts = []
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            if span.get("type") == ContentType.TEXT:
                text_parts.append(span.get("content", ""))
    return "".join(text_parts).strip()


def _normalize_formula_tag_content(tag_content):
    tag_content = full_to_half(tag_content.strip())
    if tag_content.startswith("("):
        tag_content = tag_content[1:].strip()
    if tag_content.endswith(")"):
        tag_content = tag_content[:-1].strip()
    return tag_content


def _get_interline_equation_span(block):
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            if span.get("type") == ContentType.INTERLINE_EQUATION:
                return span
    return None


def _append_formula_number_tag(equation_block, formula_number_block):
    equation_span = _get_interline_equation_span(equation_block)
    tag_content = _normalize_formula_tag_content(
        _extract_text_from_block(formula_number_block)
    )
    if equation_span is None or not tag_content:
        return False

    formula = equation_span.get("content", "")
    if not formula:
        return False

    if "\\tag{" in formula:
        return f"\\tag{{{tag_content}}}" in formula
    equation_span["content"] = f"{formula}\\tag{{{tag_content}}}"
    return True


def _optimize_formula_number_blocks(pdf_info_list):
    for page_info in pdf_info_list:
        optimized_blocks = []
        blocks = page_info.get("preproc_blocks", [])
        for index, block in enumerate(blocks):
            if block.get("type") != BlockType.FORMULA_NUMBER:
                optimized_blocks.append(block)
                continue

            prev_block = blocks[index - 1] if index > 0 else None
            if (
                prev_block
                and prev_block.get("type") == BlockType.INTERLINE_EQUATION
                and _append_formula_number_tag(prev_block, block)
            ):
                continue

            next_block = blocks[index + 1] if index + 1 < len(blocks) else None
            next_next_block = blocks[index + 2] if index + 2 < len(blocks) else None
            if (
                next_block
                and next_block.get("type") == BlockType.INTERLINE_EQUATION
                and (
                    next_next_block is None
                    or next_next_block.get("type") != BlockType.FORMULA_NUMBER
                )
                and _append_formula_number_tag(next_block, block)
            ):
                continue

            # Reading order may put a paragraph between a displayed equation
            # and its right-aligned number. Pair by the shared horizontal row.
            number_box = block["bbox"]
            page_width = page_info.get("page_size", [0])[0]
            row_equations = []
            for candidate in blocks:
                if candidate.get("type") != BlockType.INTERLINE_EQUATION:
                    continue
                equation_box = candidate["bbox"]
                overlap = max(0, min(number_box[3], equation_box[3])
                              - max(number_box[1], equation_box[1]))
                min_height = min(number_box[3] - number_box[1],
                                 equation_box[3] - equation_box[1])
                gap = max(0, number_box[0] - equation_box[2])
                if (min_height > 0 and overlap / min_height >= 0.5
                        and number_box[0] >= equation_box[0]
                        and gap <= 0.4 * page_width):
                    row_equations.append(candidate)
            if row_equations:
                closest = min(row_equations, key=lambda candidate: abs(
                    (candidate["bbox"][1] + candidate["bbox"][3])
                    - (number_box[1] + number_box[3])
                ))
                if _append_formula_number_tag(closest, block):
                    continue

            if not _extract_text_from_block(block):
                continue

            block["type"] = BlockType.TEXT
            optimized_blocks.append(block)

        page_info["preproc_blocks"] = optimized_blocks


_STANDALONE_FORMULA_NUMBER = re.compile(r"\(\s*([0-9]{1,4})\s*\)")
_NUMERIC_FORMULA_TAG = re.compile(r"\\tag\{([0-9]{1,4})\}\s*$")


def _recover_ocr_formula_numbers(page_info):
    """Recover a detached number in a single column using an existing preceding tag."""
    blocks = page_info["preproc_blocks"]
    page_width = page_info["page_size"][0]
    remove = set()
    previous_tag = None
    for i, equation in enumerate(blocks):
        if equation["type"] != BlockType.INTERLINE_EQUATION:
            continue
        span = _get_interline_equation_span(equation)
        content = span.get("content", "") if span else ""
        anchor = previous_tag
        match = _NUMERIC_FORMULA_TAG.search(content)
        # Use recognized tags as anchors. A recovered tag cannot seed another recovery.
        previous_tag = (int(match[1]), equation["bbox"]) if match else None
        if not anchor or not content or "\\tag{" in content or i + 2 >= len(blocks):
            continue
        number, prose = blocks[i + 1:i + 3]
        if (number["type"] != BlockType.TEXT or prose["type"] != BlockType.TEXT
                or len(number.get("lines", ())) != 1 or len(_extract_text_from_block(prose)) < 8):
            continue
        spans = number["lines"][0].get("spans", ())
        if not spans or any(span.get("type") != ContentType.TEXT for span in spans):
            continue
        label = _STANDALONE_FORMULA_NUMBER.fullmatch(full_to_half(_extract_text_from_block(number)))
        if not label or int(label[1]) != anchor[0] + 1:
            continue
        eq_left, eq_top, eq_right, eq_bottom = equation["bbox"]
        nx, ny, nr, nb = number["bbox"]
        px, py, pr, _ = prose["bbox"]
        height = nb - ny
        eq_center = (eq_left + eq_right) / 2
        anchor_box = anchor[1]
        anchor_center = (anchor_box[0] + anchor_box[2]) / 2
        if (
            height > 0 and 0 < nr - nx <= 3 * height
            and pr - px >= 0.55 * page_width
            and abs(eq_center - page_width / 2) <= 0.12 * page_width
            and abs(anchor_center - eq_center) <= 0.15 * page_width
            and anchor_box[3] <= eq_top
            and 0 < ny - eq_bottom <= 1.6 * height
            and 0 < py - nb <= 2.5 * height
            and 0.15 * height <= nx - px <= 1.5 * height
            and nr < eq_center
            and _append_formula_number_tag(equation, number)
        ):
            remove.add(i + 1)
    if remove:
        page_info["preproc_blocks"] = [block for i, block in enumerate(blocks) if i not in remove]


def result_to_middle_json(
    model_list,
    images_list,
    page_dict_list,
    image_writer,
    lang=None,
    ocr_enable=False,
    formula_enabled=True,
    ocr_config=None,
    image_config=None,
    batch_idx=0, pdf_pages_batch=0
):
    """
    将模型输出转换为中间 JSON 格式
    
    Args:
        model_list: 模型输出列表
        images_list: 图像列表
        page_dict_list: PDF 页面字典列表
        image_writer: 图像写入器
        lang: 语言
        ocr_enable: 整份文档的 OCR 标志，或按当前批次页序排列的标志元组
        formula_enabled: 是否启用公式识别
        ocr_config: OCR 配置
        image_config: 图像配置
        
    Returns:
        中间 JSON 格式数据
    """
    middle_json = {
        "pdf_info": [],
        "_backend": "pipeline",
        "_version_name": __version__
    }
    
    formula_enabled = get_formula_enable(formula_enabled)
    
    # 检查是否使用 VL OCR
    atom_model_manager = AtomModelSingleton()
    ocr_model = atom_model_manager.get_atom_model(
        atom_model_name='ocr',
        lang=lang,
        ocr_config=ocr_config,
    )
    use_vl_ocr = isinstance(ocr_model, CustomBaseModel)
    rotated_pages = {}
    
    try:
        for page_index, page_model_info in tqdm(enumerate(model_list), total=len(model_list), desc="Processing pages"):
            page_dict = page_dict_list[page_index]
            image_dict = images_list[page_index]
            page_ocr_enabled = ocr_enable[page_index] if isinstance(ocr_enable, tuple) else ocr_enable

            rectify_info = (
                page_dict.pop("_layout_rectify", None)
                or page_model_info.get("page_info", {}).get("_layout_rectify")
            )
            turns = page_model_info.get("page_info", {}).get("_layout_quarter_turns", 0)
            image_context = nullcontext()
            if rectify_info is not None:
                orig_size = tuple(map(int, page_dict["size"]))
                orig_scale = float(image_dict["scale"])
                image, page_dict, new_scale = rectified_page(
                    image_dict["img_pil"], page_dict, rectify_info, orig_scale
                )
                rotated_pages[page_index] = ("rectify", orig_size, rectify_info["matrix"], orig_scale, new_scale)
                image_context = image
                image_dict = {**image_dict, "img_pil": image, "scale": new_scale}
            elif turns:
                rotated_pages[page_index] = ("turns", tuple(map(int, page_dict["size"])), turns)
                image, page_dict = upright_page(image_dict["img_pil"], page_dict, turns)
                image_context = image
                image_dict = {**image_dict, "img_pil": image}

            with image_context:
                page_info = page_model_info_to_page_info(
                    page_model_info, image_dict, page_dict, image_writer, page_index + batch_idx * pdf_pages_batch,
                    ocr_enable=page_ocr_enabled, formula_enabled=formula_enabled,
                    image_config=image_config, use_vl_ocr=use_vl_ocr
                )

            if page_info is None:
                page_w, page_h = map(int, page_dict['size'])
                page_info = make_page_info_dict([], page_index + batch_idx * pdf_pages_batch, page_w, page_h, [])

            middle_json["pdf_info"].append(page_info)
    finally:
        # 页面信息生成后，原始页面图和 PDF 内嵌图都不再参与后处理。
        for image_dict in images_list:
            pil_image = image_dict.get('img_pil')
            if pil_image is not None:
                try:
                    pil_image.close()
                except Exception:
                    pass
        for page_dict in page_dict_list:
            for image_dict in page_dict.get('ori_image_list', []):
                pil_image = image_dict.get('pil_image')
                if pil_image is not None:
                    try:
                        pil_image.close()
                    except Exception:
                        pass
            page_dict['ori_image_list'] = []
    
    # 后置 OCR 处理 (仅在非 VL OCR 模式下)
    if not use_vl_ocr:
        _post_process_ocr(middle_json, lang, ocr_config)
    
    _optimize_formula_number_blocks(middle_json["pdf_info"])
    for i, page_info in enumerate(middle_json["pdf_info"]):
        page_ocr_enabled = ocr_enable[i] if isinstance(ocr_enable, tuple) else ocr_enable
        if page_ocr_enabled:
            _recover_ocr_formula_numbers(page_info)
    
    # 分段处理
    para_split(middle_json["pdf_info"])
    
    # 表格跨页合并
    cross_page_table_merge(middle_json["pdf_info"])

    for page_index, spec in rotated_pages.items():
        if spec[0] == "rectify":
            _, original_size, matrix, orig_scale, rect_scale = spec
            restore_rectified_coordinates(
                middle_json["pdf_info"][page_index], original_size, matrix, orig_scale, rect_scale
            )
        else:
            _, original_size, turns = spec
            restore_page_coordinates(middle_json["pdf_info"][page_index], original_size, turns)
    
    
    return middle_json


def _post_process_ocr(middle_json, lang, ocr_config):
    """后置 OCR 处理"""
    need_ocr_list = []
    img_crop_list = []
    text_block_list = []
    
    for page_info in middle_json["pdf_info"]:
        for block in page_info['preproc_blocks']:
            if block['type'] in ['table', 'image']:
                for sub_block in block['blocks']:
                    if sub_block['type'] in ['image_caption', 'image_footnote', 'table_caption', 'table_footnote']:
                        text_block_list.append(sub_block)
            elif block['type'] in ['text', 'title', 'formula_number']:
                text_block_list.append(block)
        
        for block in page_info['discarded_blocks']:
            text_block_list.append(block)
    
    for block in text_block_list:
        for line in block['lines']:
            for span in line['spans']:
                if 'np_img' in span:
                    need_ocr_list.append(span)
                    img_crop_list.append(span['np_img'])
                    span.pop('np_img')
    
    if img_crop_list:
        try:
            ocr_model = AtomModelSingleton().get_atom_model(
                atom_model_name='ocr',
                lang=lang,
                ocr_config=ocr_config,
            )
            ocr_res_list = ocr_model.ocr(img_crop_list, det=False, tqdm_enable=True)[0]
        except (FileNotFoundError, ImportError, RuntimeError) as exc:
            if not all(s.get("_repair_native") and s.get("content", "").strip() for s in need_ocr_list):
                raise
            logger.warning("Local OCR unavailable, keeping native PDF text: {}", exc)
            for span in need_ocr_list:
                span.pop("_repair_native")
            return
        
        assert len(ocr_res_list) == len(need_ocr_list), \
            f'ocr_res_list: {len(ocr_res_list)}, need_ocr_list: {len(need_ocr_list)}'
        
        for span, (ocr_text, ocr_score) in zip(need_ocr_list, ocr_res_list):
            # A local repair carries its native text until OCR gives a usable replacement.
            if span.pop("_repair_native", False) and not (ocr_score >= 0.8 and ocr_text and ocr_text.strip()):
                continue
            if ocr_score > OcrConfidence.min_confidence:
                span['content'] = ocr_text
                span['score'] = float(f"{ocr_score:.3f}")
            else:
                span['content'] = ''
                span['score'] = 0.0


def make_page_info_dict(blocks, page_id, page_w, page_h, discarded_blocks):
    """构造页面信息字典"""
    return {
        'preproc_blocks': blocks,
        'page_idx': page_id,
        'page_size': [page_w, page_h],
        'discarded_blocks': discarded_blocks,
    }
