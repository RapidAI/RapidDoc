# Copyright (c) Opendatalab. All rights reserved.
import collections
import re
import math
import statistics
import uuid
from collections import Counter

import cv2
import numpy as np

from rapid_doc.utils.boxbase import calculate_overlap_area_in_bbox1_area_ratio, calculate_iou, \
    get_minbox_if_overlap_by_ratio, merge_adjacent_bboxes, is_in
from rapid_doc.utils.enum_class import BlockType, ContentType
from rapid_doc.utils.ocr_utils import update_det_boxes
from rapid_doc.utils.pdf_image_tools import get_crop_np_img
from rapid_doc.utils.pdf_text_tool import get_page


_STANDARD_TEXT_ROTATIONS_DEGREES = (0.0, 90.0, 180.0, 270.0)
_ROTATION_TOLERANCE_DEGREES = 0.1


def _is_supported_rotation(rotation) -> bool:
    """Return whether a pdftext radian angle is an orthogonal text direction."""
    try:
        rotation_radians = float(rotation or 0.0)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(rotation_radians):
        return False

    rotation_degrees = math.degrees(rotation_radians) % 360.0
    return any(
        abs((rotation_degrees - angle + 180.0) % 360.0 - 180.0)
        < _ROTATION_TOLERANCE_DEGREES
        for angle in _STANDARD_TEXT_ROTATIONS_DEGREES
    )


def remove_outside_spans(spans, all_bboxes, all_discarded_blocks):
    def get_block_bboxes(blocks, block_type_list):
        return [block[0:4] for block in blocks if block[7] in block_type_list]

    image_bboxes = get_block_bboxes(all_bboxes, [BlockType.IMAGE_BODY])
    table_bboxes = get_block_bboxes(all_bboxes, [BlockType.TABLE_BODY])
    other_block_type = []
    for block_type in BlockType.__dict__.values():
        if not isinstance(block_type, str):
            continue
        if block_type not in [BlockType.IMAGE_BODY, BlockType.TABLE_BODY]:
            other_block_type.append(block_type)
    other_block_bboxes = get_block_bboxes(all_bboxes, other_block_type)
    discarded_block_bboxes = get_block_bboxes(all_discarded_blocks, [BlockType.DISCARDED])

    new_spans = []

    for span in spans:
        span_bbox = span['bbox']
        span_type = span['type']

        if any(calculate_overlap_area_in_bbox1_area_ratio(span_bbox, block_bbox) > 0.4 for block_bbox in
               discarded_block_bboxes):
            new_spans.append(span)
            continue

        if span_type == ContentType.IMAGE:
            if any(calculate_overlap_area_in_bbox1_area_ratio(span_bbox, block_bbox) > 0.5 for block_bbox in
                   image_bboxes):
                new_spans.append(span)
        elif span_type == ContentType.TABLE:
            if any(calculate_overlap_area_in_bbox1_area_ratio(span_bbox, block_bbox) > 0.5 for block_bbox in
                   table_bboxes):
                new_spans.append(span)
        else:
            if any(calculate_overlap_area_in_bbox1_area_ratio(span_bbox, block_bbox) > 0.5 for block_bbox in
                   other_block_bboxes):
                new_spans.append(span)

    return new_spans


def _recovered_duplicate(span1, span2):
    for candidate, existing in ((span1, span2), (span2, span1)):
        if (candidate.get("layout_recovered_text")
                and not existing.get("layout_recovered_text")
                and existing["type"] in (
                    ContentType.TEXT, ContentType.INLINE_EQUATION, ContentType.INTERLINE_EQUATION,
                )
                and existing.get("content")
                and get_minbox_if_overlap_by_ratio(candidate["bbox"], existing["bbox"], 0.65) is not None):
            return candidate
    return None


def remove_overlaps_low_confidence_spans(spans):
    dropped_spans = []
    #  删除重叠spans中置信度低的的那些
    for span1 in spans:
        for span2 in spans:
            if span1 != span2:
                # span1 或 span2 任何一个都不应该在 dropped_spans 中
                if span1 in dropped_spans or span2 in dropped_spans:
                    continue
                else:
                    recovered = _recovered_duplicate(span1, span2)
                    if recovered is not None:
                        dropped_spans.append(recovered)
                        continue
                    if calculate_iou(span1['bbox'], span2['bbox']) > 0.9:
                        if span1['score'] < span2['score']:
                            span_need_remove = span1
                        else:
                            span_need_remove = span2
                        if (
                            span_need_remove is not None
                            and span_need_remove not in dropped_spans
                        ):
                            dropped_spans.append(span_need_remove)

    if len(dropped_spans) > 0:
        for span_need_remove in dropped_spans:
            spans.remove(span_need_remove)

    return spans, dropped_spans


def _media_edge_caption(text, media, blocks):
    # PDF text spans are still empty here. Use the caption's own layout box
    # and the media edge, never confidence or the order of the two detections.
    if (text["type"] != ContentType.TEXT or media["type"] not in (ContentType.IMAGE, ContentType.TABLE)
            or text.get("original_label") not in ("figure_title", "table_title", "vision_footnote")
            or text.get("original_order") is None or media.get("latex")):
        return False
    _, top, _, bottom = text["bbox"]
    _, start, _, end = media["bbox"]
    height = bottom - top
    if height <= 0 or end - start < 3 * height:
        return False
    for block in blocks:
        if (block[11] != text["original_order"] or block[10] != text["original_label"]
                or block[7] not in (BlockType.TEXT, BlockType.TITLE, BlockType.IMAGE_CAPTION,
                                    BlockType.TABLE_CAPTION, BlockType.IMAGE_FOOTNOTE, BlockType.TABLE_FOOTNOTE)):
            continue
        if ((block[1] < start and abs(top - start) <= height)
                or (block[3] > end and abs(bottom - end) <= height)):
            if calculate_overlap_area_in_bbox1_area_ratio(text["bbox"], block[:4]) > 0.5:
                return True
    return False


def remove_overlaps_min_spans(spans, *, blocks=(), page_area=None, table_checks=None):
    dropped_spans = []
    text_blocks = {
        block[11]: block[:4]
        for block in blocks
        if block[7] in (BlockType.TEXT, BlockType.TITLE) and block[11] is not None
    }
    # 删除重叠 spans 中较小的那些
    for span1 in spans:
        for span2 in spans:
            if span1 != span2:
                # span1 或 span2 任何一个都不应该在 dropped_spans 中
                if span1 in dropped_spans or span2 in dropped_spans:
                    continue
                else:
                    recovered = _recovered_duplicate(span1, span2)
                    if recovered is not None:
                        dropped_spans.append(recovered)
                        continue
                    if ({span1['type'], span2['type']} == {ContentType.IMAGE, ContentType.TEXT}
                            and any(s['type'] == ContentType.TEXT and s.get('native_text_region') for s in (span1, span2))):
                        # A separately owned native foreground is not a duplicate
                        # of the background image behind it.
                        continue
                    if any(
                        text.get('layout_recovered_text')
                        and (background['type'] == ContentType.IMAGE
                             or (background['type'] == ContentType.TABLE
                                 and not (background.get('html') or background.get('latex'))))
                        for text, background in ((span1, span2), (span2, span1))
                    ):
                        continue
                    overlap_box = get_minbox_if_overlap_by_ratio(
                        span1['bbox'], span2['bbox'], 0.65
                    )
                    if overlap_box is not None:
                        # 如果重叠双方任意一个是 seal，则不要删除
                        if span1.get("original_label") == "seal" or span2.get("original_label") == "seal":
                            continue

                        smaller, larger = (span1, span2) if span1['bbox'] == overlap_box else (span2, span1)
                        if _media_edge_caption(smaller, larger, blocks):
                            if larger["type"] == ContentType.IMAGE or not larger.get("html"):
                                continue
                            if table_checks is not None:
                                table_checks.setdefault(id(smaller), set()).add(larger["html"])
                                continue
                        if (page_area is not None and smaller['type'] == ContentType.TEXT
                                and smaller.get('content') and larger['type'] == ContentType.IMAGE):
                            left, top, right, bottom = larger['bbox']
                            owner = text_blocks.get(smaller.get('original_order'))
                            # The OCR came from its own layout block on top of a large image.
                            if ((right - left) * (bottom - top) >= 0.5 * page_area
                                    and owner is not None
                                    and calculate_overlap_area_in_bbox1_area_ratio(smaller['bbox'], owner) > 0.5):
                                continue

                        span_need_remove = next(
                            (span for span in spans if span['bbox'] == overlap_box),
                            None
                        )
                        # 如果待删除的是 seal，也不要删除
                        if (
                            span_need_remove is not None
                            and span_need_remove not in dropped_spans
                            and span_need_remove.get("original_label") != "seal"
                        ):
                            dropped_spans.append(span_need_remove)

    if len(dropped_spans) > 0:
        for span_need_remove in dropped_spans:
            spans.remove(span_need_remove)

    return spans, dropped_spans


def __replace_ligatures(text: str):
    ligatures = {
        'ﬁ': 'fi', 'ﬂ': 'fl', 'ﬀ': 'ff', 'ﬃ': 'ffi', 'ﬄ': 'ffl', 'ﬅ': 'ft', 'ﬆ': 'st'
    }
    return re.sub('|'.join(map(re.escape, ligatures.keys())), lambda m: ligatures[m.group()], text)

def __replace_unicode(text: str):
    ligatures = {
        '\r\n': '', '\u0002': '-',
    }
    return re.sub('|'.join(map(re.escape, ligatures.keys())), lambda m: ligatures[m.group()], text)

"""pdf_text bbox提取"""
def txt_spans_bbox_extract(page_dict, input_res, mfd_res, scale, useful_list):
    paste_x, paste_y, xmin, ymin, xmax, ymax, new_width, new_height = useful_list
    poly = input_res['poly']
    input_res_bbox = [poly[0]/scale, poly[1]/scale, poly[4]/scale, poly[5]/scale]

    page_text_span = []
    for block in page_dict['blocks']:
        for line in block['lines']:
            if not _is_supported_rotation(line.get('rotation', 0.0)):
                # 跳过非 0/90/180/270 度的斜向文字。
                continue
            for span in line['spans']:
                bbox = span['bbox'].bbox  # 获取坐标框
                text = span['text']  # 获取文字内容
                if calculate_text_in_span(bbox, input_res_bbox, text):
                    page_text_span.append(span)
    # 合并相邻或重叠的文字框
    page_text_span = merge_adjacent_bboxes(page_text_span)
    page_text_bbox = [item['bbox'] for item in page_text_span if 'bbox' in item]
    dt_boxes = []
    # 转换为和ocr-det一样的格式
    for bbox in page_text_bbox:
        bbox = [bbox[0]*scale, bbox[1]*scale, bbox[2]*scale, bbox[3]*scale]
        p1 = [round(bbox[0] + paste_x - xmin, 2), round(bbox[1] + paste_y - ymin, 2)]
        p2 = [round(bbox[2] + paste_x - xmin, 2), round(bbox[1] + paste_y - ymin, 2)]
        p3 = [round(bbox[2] + paste_x - xmin, 2), round(bbox[3] + paste_y - ymin, 2)]
        p4 = [round(bbox[0] + paste_x - xmin, 2), round(bbox[3] + paste_y - ymin, 2)]
        bbox = [p1, p2, p3, p4]
        dt_boxes.append(bbox)
    # 根据公式位置更新检测框
    if mfd_res:
        dt_boxes = update_det_boxes(dt_boxes, mfd_res)
    if not dt_boxes:
        # pdf里提取不到，用ocr-det提取
        input_res['need_ocr_det'] = True
    return dt_boxes


"""most_angle bbox提取（表格里的文字）"""
def txt_most_angle_extract_table(page_dict, table_res_dict, scale):
    input_res = table_res_dict['table_res']
    poly = input_res['poly']
    input_res_bbox = [poly[0]/scale, poly[1]/scale, poly[4]/scale, poly[5]/scale]
    try:
        page_rotation = float(page_dict.get('rotation', 0) or 0)
    except (TypeError, ValueError):
        page_rotation = 0.0
    if not math.isfinite(page_rotation):
        page_rotation = 0.0
    page_rotation %= 360.0

    angles = []  # 所有行的旋转角度
    page_text_span = []
    for block in page_dict['blocks']:
        for line in block['lines']:
            try:
                line_rotation = float(line.get('rotation', 0) or 0)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(line_rotation):
                continue

            # pdftext 返回字符在 PDF 原始坐标系中的弧度方向；渲染图片已应用
            # 页面 /Rotate，因此表格方向必须使用二者叠加后的视觉角度。
            angle_deg = int(round(math.degrees(line_rotation) + page_rotation)) % 360
            for span in line['spans']:
                bbox = span['bbox'].bbox  # 获取坐标框
                text = span['text']  # 获取文字内容
                if not text or not text.strip():
                    continue
                if calculate_text_in_span(bbox, input_res_bbox, text):
                    angles.append(angle_deg)
                    page_text_span.append(span)
    if angles:
        angle_counts = Counter(angles)
        most_angle = angle_counts.most_common(1)[0][0]  # 取最多的角度
    else:
        most_angle = 0
    return str(most_angle), angles

"""判断是否是背景图（背景图片里有文字）"""
def txt_in_ori_image(page_dict, ori_image_bbox):
    for block in page_dict['blocks']:
        for line in block['lines']:
            for span in line['spans']:
                bbox = span['bbox'].bbox  # 获取坐标框
                text = span['text']  # 获取文字内容
                if calculate_text_in_span(bbox, ori_image_bbox, text):
                    return True
    return False


"""提取表格里的图片"""
def extract_table_fill_image(page_dict, table_res_dict, scale, table_extract_original_image):
    input_res = table_res_dict['table_res']
    ori_image_list = page_dict['ori_image_list']
    useful_list = table_res_dict['useful_list']
    layout_image_list = input_res.get('layout_image_list', [])

    paste_x, paste_y, xmin, ymin, xmax, ymax, new_width, new_height = useful_list
    poly = input_res['poly']
    input_res_bbox = [poly[0]/scale, poly[1]/scale, poly[4]/scale, poly[5]/scale]
    image_res = []

    if table_extract_original_image and ori_image_list:
        for image in ori_image_list:
            # 找到在表格里的图片
            bbox = image['bbox']
            # calculate_iou如果大于0.9，这个表格可能是图片
            if is_in(bbox, input_res_bbox) and calculate_iou(bbox, input_res_bbox) < 0.9:
                # 把坐标转为相对于表格的坐标
                bbox = [bbox[0] * scale, bbox[1] * scale, bbox[2] * scale, bbox[3] * scale]
                image['ori_bbox'] = bbox
                p1 = [bbox[0] + paste_x - xmin, bbox[1] + paste_y - ymin]
                p2 = [bbox[2] + paste_x - xmin, bbox[1] + paste_y - ymin]
                p3 = [bbox[2] + paste_x - xmin, bbox[3] + paste_y - ymin]
                p4 = [bbox[0] + paste_x - xmin, bbox[3] + paste_y - ymin]
                image['ocr_bbox'] = [p1, p2, p3, p4]
                # image['pil_image'].save(f"{image['uuid']}.png")
                image_res.append(image)
    if not image_res and layout_image_list:
        # pypdfium2获取不到图片，使用版面识别的表格里的图片
        # 把坐标转为相对于表格的坐标
        for image in layout_image_list:
            # 把坐标转为相对于表格的坐标
            bbox = image['poly']
            bbox = [bbox[0], bbox[1], bbox[4], bbox[5]]
            image['ori_bbox'] = bbox
            p1 = [bbox[0] + paste_x - xmin, bbox[1] + paste_y - ymin]
            p2 = [bbox[2] + paste_x - xmin, bbox[1] + paste_y - ymin]
            p3 = [bbox[2] + paste_x - xmin, bbox[3] + paste_y - ymin]
            p4 = [bbox[0] + paste_x - xmin, bbox[3] + paste_y - ymin]
            image['bbox'] = bbox
            image['ocr_bbox'] = [p1, p2, p3, p4]
            image_res.append(image)
        # 把image_res放到page_dict里面，方便后续保存图片
    if not page_dict.get('table_fill_image_list'):
        page_dict['table_fill_image_list'] = image_res
    else:
        page_dict['table_fill_image_list'].extend(image_res)
    # table_res_dict['table_res'].pop('layout_image_list', None)
    return image_res

"""pdf_text dict方案 char级别"""
def _vertical_source_space(left, gap, right):
    """仅恢复 PDFium 单独分行的零面积英文空格，不根据字距猜测。"""
    angle = left.get("rotation")
    if not isinstance(angle, (float, int)) or abs(math.sin(angle)) < 0.999 or right.get("rotation") != angle:
        return False
    x, y, x1, y1 = gap["bbox"].bbox
    if x != x1 or y != y1 or len(gap["spans"]) != 1 or not left["spans"] or not right["spans"]:
        return False
    a, space, b = left["spans"][-1], gap["spans"][0], right["spans"][0]
    if space["text"] != " " or len(space["chars"]) != 1 or not a["chars"] or not b["chars"]:
        return False
    separator = space["chars"][0]
    index = separator.get("char_idx")
    if (separator["char"] != " " or not isinstance(index, int)
            or a["chars"][-1].get("char_idx") != index - 1 or b["chars"][0].get("char_idx") != index + 1
            or not "!" <= a["text"][-1:] <= "~" or not "!" <= b["text"][:1] <= "~"):
        return False
    lbox, rbox = left["bbox"].bbox, right["bbox"].bbox
    width = min(lbox[2] - lbox[0], rbox[2] - rbox[0])
    top, bottom = (lbox, rbox) if math.sin(angle) > 0 else (rbox, lbox)
    return (width > 0 and min(lbox[2], rbox[2]) - max(lbox[0], rbox[0]) >= 0.75 * width
            and top[3] - 0.1 <= y <= bottom[1] + 0.1)


def txt_spans_extract(pdf_page_or_dict, spans, input_img, scale, all_bboxes, all_discarded_blocks, return_word_box=False, useful_list=None):
    # 判断类型
    if isinstance(pdf_page_or_dict, dict):
        page_dict = pdf_page_or_dict
    else:
        # 是 pdfium.PdfPage
        page_dict = get_page(pdf_page_or_dict)

    page_all_chars = []
    page_all_lines = []
    for block in page_dict['blocks']:
        for line in block['lines']:
            if not _is_supported_rotation(line.get('rotation', 0.0)):
                # 跳过非 0/90/180/270 度的斜向文字。
                continue
            page_all_lines.append(line)
            for span in line['spans']:
                for char in span['chars']:
                    page_all_chars.append(char)

    # 计算所有sapn的高度的中位数
    span_height_list = []
    for span in spans:
        if span['type'] in [ContentType.TEXT]:
            if span.get('docvortex_native_text'):
                continue
            span_height = span['bbox'][3] - span['bbox'][1]
            span['height'] = span_height
            span['width'] = span['bbox'][2] - span['bbox'][0]
            span_height_list.append(span_height)
    if len(span_height_list) == 0:
        return spans
    else:
        median_span_height = statistics.median(span_height_list)

    useful_spans = []
    unuseful_spans = []
    # 纵向span的两个特征：1. 高度超过多个line 2. 高宽比超过某个值
    vertical_spans = []
    for span in spans:
        if span['type'] in [ContentType.TEXT]:
            if span.get('docvortex_native_text'):
                continue
            for block in all_bboxes + all_discarded_blocks:
                if block[7] in [BlockType.IMAGE_BODY, BlockType.TABLE_BODY, BlockType.INTERLINE_EQUATION]:
                    continue
                if calculate_overlap_area_in_bbox1_area_ratio(span['bbox'], block[0:4]) > 0.5:
                    if span['height'] > median_span_height * 3 and span['height'] > span['width'] * 3:
                        vertical_spans.append(span)
                    elif block in all_bboxes:
                        useful_spans.append(span)
                    else:
                        unuseful_spans.append(span)
                    break

    """垂直的span框直接用line进行填充"""
    if len(vertical_spans) > 0:
        prior_index, prior_span = -1, None
        for i, pdfium_line in enumerate(page_all_lines):
            for span in vertical_spans:
                if calculate_overlap_area_in_bbox1_area_ratio(pdfium_line['bbox'].bbox, span['bbox']) > 0.5:
                    if (prior_span is span and i == prior_index + 2
                            and _vertical_source_space(page_all_lines[i - 2], page_all_lines[i - 1], pdfium_line)):
                        span['content'] += ' '
                    prior_index, prior_span = i, span
                    for pdfium_span in pdfium_line['spans']:
                        span['content'] += pdfium_span['text']
                    break

        for span in vertical_spans:
            if len(span['content']) == 0:
                spans.remove(span)

    """水平的span框先用char填充，再用ocr填充空的span框"""
    new_spans = []

    for span in useful_spans + unuseful_spans:
        if span['type'] in [ContentType.TEXT]:
            span['chars'] = []
            new_spans.append(span)

    need_ocr_spans = fill_char_in_spans(new_spans, page_all_chars, median_span_height, return_word_box, useful_list, scale)

    """对未填充的span进行ocr"""
    if len(need_ocr_spans) > 0:

        for span in need_ocr_spans:
            repair = span.pop("_repair_native", False)
            # 对span的bbox截图再ocr
            span_pil_img = get_crop_np_img(span['bbox'], input_img, scale)
            if span_pil_img is None or span_pil_img.size == 0:
                if not repair:
                    spans.remove(span)
                continue
            span_img = cv2.cvtColor(span_pil_img, cv2.COLOR_RGB2BGR)
            # 计算span的对比度，低于0.17的span不进行ocr，等于0.17的临界框保留给后置OCR。
            if calculate_contrast(span_img, img_mode='bgr') < 0.17:
                if not repair:
                    spans.remove(span)
                continue

            if repair:
                span['_repair_native'] = True
            else:
                span['content'] = ''
                span['score'] = 1.0
            span['np_img'] = span_img

    return spans


def fill_char_in_spans(spans, all_chars, median_span_height, return_word_box=False, useful_list=None, scale=None):
    # 简单从上到下排一下序
    spans = sorted(spans, key=lambda x: x['bbox'][1])

    grid_size = median_span_height
    grid = collections.defaultdict(list)
    for i, span in enumerate(spans):
        start_cell = int(span['bbox'][1] / grid_size)
        end_cell = int(span['bbox'][3] / grid_size)
        for cell_idx in range(start_cell, end_cell + 1):
            grid[cell_idx].append(i)

    for char in all_chars:
        char_center_y = (char['bbox'][1] + char['bbox'][3]) / 2
        cell_idx = int(char_center_y / grid_size)

        candidate_span_indices = grid.get(cell_idx, [])

        for span_idx in candidate_span_indices:
            span = spans[span_idx]
            if calculate_char_in_span(char['bbox'], span['bbox'], char['char']):
                span['chars'].append(char)
                break

    need_ocr_spans = []
    for span in spans:
        # The table path has a separate recognizer and passes crop coordinates.
        repair = useful_list is None and not return_word_box and any(
            c.get("unicode_map_error") and not c["char"].isspace() for c in span["chars"]
        )
        chars_to_content(span, return_word_box, useful_list, scale)
        if repair and span.get("content"):
            span["_repair_native"] = True
        # 有的span中虽然没有字但有一两个空的占位符，用宽高和content长度过滤
        if repair or len(span['content']) * span['height'] < span['width'] * 0.5:
            # logger.info(f"maybe empty span: {len(span['content'])}, {span['height']}, {span['width']}")
            need_ocr_spans.append(span)
        del span['height'], span['width']
    return need_ocr_spans


LINE_STOP_FLAG = ('.', '!', '?', '。', '！', '？', ')', '）', '"', '”', "'", '’', '`', ':', '：', ';', '；', ']', '】', '}', '>', '》', '、', ',', '，', '-', '—', '–',)
LINE_START_FLAG = ('(', '（', '"', '“', '‘', '【', '{', '《', '<', '「', '『', '[',)

Span_Height_Radio = 0.33  # 字符的中轴和span的中轴高度差不能超过1/3span高度
def calculate_char_in_span(char_bbox, span_bbox, char, span_height_radio=Span_Height_Radio):
    char_center_x = (char_bbox[0] + char_bbox[2]) / 2
    char_center_y = (char_bbox[1] + char_bbox[3]) / 2
    span_center_y = (span_bbox[1] + span_bbox[3]) / 2
    span_height = span_bbox[3] - span_bbox[1]

    if (
        span_bbox[0] < char_center_x < span_bbox[2]
        and span_bbox[1] < char_center_y < span_bbox[3]
        and abs(char_center_y - span_center_y) < span_height * span_height_radio  # 字符的中轴和span的中轴高度差不能超过Span_Height_Radio
    ):
        return True
    else:
        # 如果char是LINE_STOP_FLAG，就不用中心点判定，换一种方案（左边界在span区域内，高度判定和之前逻辑一致）
        # 主要是给结尾符号一个进入span的机会，这个char还应该离span右边界较近
        if char in LINE_STOP_FLAG:
            if (
                (span_bbox[2] - span_height) < char_bbox[0] < span_bbox[2]
                and char_center_x > span_bbox[0]
                and span_bbox[1] < char_center_y < span_bbox[3]
                and abs(char_center_y - span_center_y) < span_height * span_height_radio
            ):
                return True
        elif char in LINE_START_FLAG:
            if (
                span_bbox[0] < char_bbox[2] < (span_bbox[0] + span_height)
                and char_center_x < span_bbox[2]
                and span_bbox[1] < char_center_y < span_bbox[3]
                and abs(char_center_y - span_center_y) < span_height * span_height_radio
            ):
                return True
        else:
            return False

def calculate_text_in_span(char_bbox, span_bbox, char):
    char_center_x = (char_bbox[0] + char_bbox[2]) / 2
    char_center_y = (char_bbox[1] + char_bbox[3]) / 2
    span_height = span_bbox[3] - span_bbox[1]

    if (
        span_bbox[0] < char_center_x < span_bbox[2]
        and span_bbox[1] < char_center_y < span_bbox[3]
    ):
        return True
    else:
        # 如果char是LINE_STOP_FLAG，就不用中心点判定，换一种方案（左边界在span区域内，高度判定和之前逻辑一致）
        # 主要是给结尾符号一个进入span的机会，这个char还应该离span右边界较近
        if char in LINE_STOP_FLAG:
            if (
                (span_bbox[2] - span_height) < char_bbox[0] < span_bbox[2]
                and char_center_x > span_bbox[0]
                and span_bbox[1] < char_center_y < span_bbox[3]
            ):
                return True
        elif char in LINE_START_FLAG:
            if (
                span_bbox[0] < char_bbox[2] < (span_bbox[0] + span_height)
                and char_center_x < span_bbox[2]
                and span_bbox[1] < char_center_y < span_bbox[3]
            ):
                return True
        else:
            return False

def chars_to_content(span, return_word_box=False, useful_list=None, scale=None):
    # 检查span中的char是否为空
    if len(span['chars']) == 0:
        pass
    else:
        # 给chars按char_idx排序
        span['chars'] = sorted(span['chars'], key=lambda x: x['char_idx'])

        # Calculate the width of each character
        char_widths = [char['bbox'][2] - char['bbox'][0] for char in span['chars']]
        # Calculate the median width
        median_width = statistics.median(char_widths)
        has_explicit_whitespace = any(char['char'].isspace() for char in span['chars'])

        content = ''
        word_result = []
        for index, char in enumerate(span['chars']):
            # 如果下一个char的x0和上一个char的x1距离超过0.25个字符宽度，则需要在中间插入一个空格
            char1 = char
            char2 = span['chars'][index + 1] if index + 1 < len(span['chars']) else None
            if not return_word_box and not has_explicit_whitespace and char2 and char2['bbox'][0] - char1['bbox'][2] > median_width * 0.25 and char['char'] != ' ' and char2['char'] != ' ':
                new_char = f"{char['char']} "
            else:
                new_char = char['char']
            content += new_char
            if return_word_box:
                word_result.append((new_char, 1 , pdf_txt_bbox_to_table_ocr_bbox(char['bbox'].bbox, useful_list, scale)))

        content = __replace_unicode(content)
        content = __replace_ligatures(content)
        content = __replace_ligatures(content)
        if span.get("original_label") == "algorithm" and not return_word_box:
            # PDFium may expose only the first blank of a monospace indent.
            chars = span["chars"]
            content = content.rstrip()
            if content.startswith(" ") and chars[0]["char"] == " " and median_width > 0:
                count = len(content) - len(content.lstrip(" "))
                if count < len(chars):
                    first, ink = chars[0]["bbox"], chars[count]["bbox"]
                    steps = (ink[0] - first[0]) / median_width
                    if (abs(first[1] - ink[1]) <= median_width / 2 and count < steps <= 64
                            and abs(steps - round(steps)) <= 0.15):
                        content = " " * (round(steps) - count) + content
            span["content"] = content
        else:
            span['content'] = content.strip()
        if return_word_box:
            span['word_result'] = word_result
    del span['chars']


"""pdf_text bbox转为相对表格的坐标"""
def pdf_txt_bbox_to_table_ocr_bbox(bbox, useful_list, scale):
    paste_x, paste_y, xmin, ymin, xmax, ymax, new_width, new_height = useful_list

    bbox = [bbox[0]*scale, bbox[1]*scale, bbox[2]*scale, bbox[3]*scale]
    # bbox = [bbox[0], bbox[1], bbox[2], bbox[3]]
    p1 = [bbox[0] + paste_x - xmin, bbox[1] + paste_y - ymin]
    p2 = [bbox[2] + paste_x - xmin, bbox[1] + paste_y - ymin]
    p3 = [bbox[2] + paste_x - xmin, bbox[3] + paste_y - ymin]
    p4 = [bbox[0] + paste_x - xmin, bbox[3] + paste_y - ymin]
    bbox = [p1, p2, p3, p4]
    return bbox


def calculate_contrast(img, img_mode) -> float:
    """
    计算给定图像的对比度。
    :param img: 图像，类型为numpy.ndarray
    :Param img_mode = 图像的色彩通道，'rgb' 或 'bgr'
    :return: 图像的对比度值
    """
    if img_mode == 'rgb':
        # 将RGB图像转换为灰度图
        gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    elif img_mode == 'bgr':
        # 将BGR图像转换为灰度图
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("Invalid image mode. Please provide 'rgb' or 'bgr'.")

    # 计算均值和标准差
    mean_value = np.mean(gray_img)
    std_dev = np.std(gray_img)
    # 对比度定义为标准差除以平均值（加上小常数避免除零错误）
    contrast = std_dev / (mean_value + 1e-6)
    # logger.debug(f"contrast: {contrast}")
    return round(contrast, 2)
