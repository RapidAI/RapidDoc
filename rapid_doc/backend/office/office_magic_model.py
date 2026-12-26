# Copyright (c) Opendatalab. All rights reserved.
import html as html_lib
import re
from typing import Literal
from urllib.parse import urlparse

from rapid_doc.utils.enum_class import ContentType, BlockType
from rapid_doc.utils.magic_model_utils import tie_up_category_by_index
from rapid_doc._vendor.docvortex_core.content.spans import inline_span_plain_text
from rapid_doc._vendor.docvortex_core.foundation._hyperlink import (
    OFFICE_EXTERNAL_HYPERLINK_SCHEMES, sanitize_hyperlink_target,
)


class MagicModel:
    def __init__(self, page_blocks: list):
        self.page_blocks = page_blocks

        blocks = []
        self.all_spans = []

        # 对caption块进行分类，将其分类为image_caption, table_caption, chart_caption
        page_blocks = classify_caption_blocks(page_blocks)

        # 解析每个块
        for index, block_info in enumerate(page_blocks):

            block_type = block_info["type"]
            if block_type in {"doc_title", "paragraph_title"}:
                block_type = BlockType.TITLE
            block_content = block_info.get("content", "")
            if not block_content and block_type not in {BlockType.CHART, BlockType.IMAGE}:
                continue

            if block_type in [
                "text",
                "title",
                "image_caption",
                "table_caption",
                "chart_caption",
                "header",
                "footer",
                "page_footnote",
            ]:
                span = parse_text_block_spans(block_content)

            elif block_type == "code":
                # Code is literal text: preserve indentation, tabs and newlines.
                span = {"type": "text", "content": str(block_content)}
            elif block_type in ["image"]:
                block_type = BlockType.IMAGE_BODY
                span = {
                    "type": ContentType.IMAGE,
                    "image_base64": block_info["image_base64"],
                }
            elif block_type in ["table"]:
                block_type = BlockType.TABLE_BODY
                span = {
                    "type": ContentType.TABLE,
                    "html": clean_table_html(block_content),
                }
            elif block_type in ["chart"]:
                block_type = BlockType.CHART_BODY
                span = {
                    "type": ContentType.CHART,
                    "content": block_content,
                }
                if block_info.get("image_base64"):
                    span["image_base64"] = block_info["image_base64"]
            elif block_type in ["equation"]:
                block_type = BlockType.INTERLINE_EQUATION
                span = {
                    "type": ContentType.INTERLINE_EQUATION,
                    "content": block_content,
                }
            elif block_type in ["list"]:
                # 解析嵌套列表结构，生成与VLM一致的blocks结构
                parsed_list = parse_list_block(block_info)
                if parsed_list:
                    # 使用外层index作为列表block的index
                    parsed_list["index"] = index
                    blocks.append(parsed_list)
                continue
            elif block_type in ["index"]:
                # 解析嵌套索引结构（目录），生成与list一致的blocks结构
                parsed_index = parse_index_block(block_info)
                if parsed_index:
                    parsed_index["index"] = index
                    blocks.append(parsed_index)
                continue
            else:
                # 未知类型，跳过
                continue

            # 处理span类型并添加到all_spans
            if isinstance(span, dict):
                line = {
                    "spans": [span]
                }
            elif isinstance(span, list):
                line = {
                    "spans":span
                }
            else:
                raise ValueError(f"Unsupported span type: {type(span)}")

            block = {
                    "type": block_type,
                    "lines": [line],
                    "index": index,
            }
            anchor = block_info.get("anchor")
            if (
                isinstance(anchor, str)
                and anchor.strip()
                and block_type in [BlockType.TITLE, BlockType.TEXT, BlockType.INTERLINE_EQUATION]
            ):
                block["anchor"] = anchor.strip()
            if block_type == BlockType.TITLE:
                block["is_numbered_style"] = block_info.get("is_numbered_style", False)
                block["level"] = block_info.get("level", 1)
                block["_numbering_depth"] = (
                    0 if block_info["type"] == "doc_title"
                    else max(1, block["level"] - 1)
                )
                section_number = block_info.get("section_number")
                if isinstance(section_number, str) and section_number.strip():
                    block["section_number"] = section_number.strip()
            blocks.append(block)

        self.image_blocks = []
        self.table_blocks = []
        self.chart_blocks = []
        self.interline_equation_blocks = []
        self.text_blocks = []
        self.title_blocks = []
        self.discarded_blocks = []
        self.list_blocks = []
        self.index_blocks = []
        for block in blocks:
            if block["type"] in [BlockType.IMAGE_BODY, BlockType.IMAGE_CAPTION, BlockType.IMAGE_FOOTNOTE]:
                self.image_blocks.append(block)
            elif block["type"] in [BlockType.TABLE_BODY, BlockType.TABLE_CAPTION, BlockType.TABLE_FOOTNOTE]:
                self.table_blocks.append(block)
            elif block["type"] in [BlockType.CHART_BODY, BlockType.CHART_CAPTION]:
                self.chart_blocks.append(block)
            elif block["type"] == BlockType.INTERLINE_EQUATION:
                self.interline_equation_blocks.append(block)
            elif block["type"] in (BlockType.TEXT, BlockType.CODE):
                self.text_blocks.append(block)
            elif block["type"] == BlockType.TITLE:
                self.title_blocks.append(block)
            elif block["type"] in [BlockType.REF_TEXT]:
                self.ref_text_blocks.append(block)
            elif block["type"] in [BlockType.PHONETIC]:
                self.phonetic_blocks.append(block)
            elif block["type"] in [BlockType.HEADER, BlockType.FOOTER, BlockType.PAGE_NUMBER, BlockType.ASIDE_TEXT, BlockType.PAGE_FOOTNOTE]:
                self.discarded_blocks.append(block)
            elif block["type"] == BlockType.LIST:
                self.list_blocks.append(block)
            elif block["type"] == BlockType.INDEX:
                self.index_blocks.append(block)
            else:
                continue

        self.image_blocks, not_include_image_blocks = fix_two_layer_blocks(
            self.image_blocks, BlockType.IMAGE, ordered_blocks=blocks
        )
        self.table_blocks, not_include_table_blocks = fix_two_layer_blocks(
            self.table_blocks, BlockType.TABLE, ordered_blocks=blocks
        )
        self.chart_blocks, not_include_chart_blocks = fix_two_layer_blocks(
            self.chart_blocks, BlockType.CHART, ordered_blocks=blocks
        )

        for block in not_include_image_blocks + not_include_table_blocks + not_include_chart_blocks:
            block["type"] = BlockType.TEXT
            self.text_blocks.append(block)


    def get_list_blocks(self):
        return self.list_blocks

    def get_index_blocks(self):
        return self.index_blocks

    def get_image_blocks(self):
        return self.image_blocks

    def get_table_blocks(self):
        return self.table_blocks

    def get_chart_blocks(self):
        return self.chart_blocks

    def get_title_blocks(self):
        return self.title_blocks

    def get_text_blocks(self):
        return self.text_blocks

    def get_interline_equation_blocks(self):
        return self.interline_equation_blocks

    def get_discarded_blocks(self):
        return self.discarded_blocks


def parse_text_block_spans(content: list[dict]) -> list[dict]:
    """Map native structured spans to RapidDoc's inline output contract."""
    if not isinstance(content, list):
        raise TypeError("Office text content must be a list of structured spans")
    output = []
    for source in content:
        kind = source["type"]
        if kind == "hyperlink":
            children = parse_text_block_spans(source.get("content", []))
            url = sanitize_hyperlink_target(
                source.get("url"), allowed_schemes=OFFICE_EXTERNAL_HYPERLINK_SCHEMES,
                allow_fragment=True, allow_relative=True,
            )
            if not url:
                output.extend(children)
                continue
            output.append({
                "type": ContentType.HYPERLINK, "url": url,
                "content": ''.join(child.get("content", "") for child in children),
                "children": children,
            })
        elif kind in {"text", "equation_inline", "code_inline"}:
            span = {
                "type": ContentType.INLINE_EQUATION if kind == "equation_inline" else kind,
                "content": source.get("content", ""),
            }
            if source.get("styles"):
                span["style"] = list(source["styles"])
            output.append(span)
        else:
            raise ValueError(f"Unsupported Office inline span type: {kind}")
    return output


def parse_list_block(list_block: dict):
    """
    递归解析嵌套列表结构，生成与VLM一致的blocks结构。

    Args:
        list_block: 列表块字典

    Returns:
        tuple: (解析后的列表block, 下一个可用索引)
    """
    content = list_block.get("content", [])
    if not content:
        return None

    blocks = []

    for item in content:
        item_type = item.get("type", "")

        if item_type == "text":
            # 解析文本项（可能包含行内公式和超链接）
            text_content = item.get("content", "")
            spans = parse_text_block_spans(text_content)
            text_block = {
                "type": BlockType.TEXT,
                "lines": [{"spans": spans}]
            }
            if item.get("list_label"):
                text_block["prefix"] = item["list_label"]
            blocks.append(text_block)

        elif item_type == "list":
            # 递归解析嵌套列表
            nested_list = parse_list_block(item)
            if nested_list:
                blocks.append(nested_list)

    # 构建当前列表block
    result = {
        "type": BlockType.LIST,
        "attribute": list_block.get("attribute", "unordered"),
        "ilevel": list_block.get("ilevel", 0),
        "blocks": blocks
    }
    if "start" in list_block:
        result["start"] = list_block["start"]

    return result


def parse_index_block(index_block: dict):
    """
    递归解析嵌套索引结构（目录），生成与list一致的blocks结构。

    Args:
        index_block: 索引块字典

    Returns:
        解析后的索引block字典，若内容为空则返回 None
    """
    content = index_block.get("content", [])
    if not content:
        return None

    blocks = []

    for item in content:
        item_type = item.get("type", "")

        if item_type == "text":
            text_content = item.get("content", "")
            spans = parse_text_block_spans(text_content)
            text_block = {
                "type": BlockType.TEXT,
                "lines": [{"spans": spans}]
            }
            anchor = item.get("anchor")
            if isinstance(anchor, str) and anchor.strip():
                text_block["anchor"] = anchor.strip()
            blocks.append(text_block)

        elif item_type == "index":
            nested_index = parse_index_block(item)
            if nested_index:
                blocks.append(nested_index)

    result = {
        "type": BlockType.INDEX,
        "ilevel": index_block.get("ilevel", 0),
        "blocks": blocks
    }

    return result


def _sanitize_table_hyperlink_href(href: str) -> str:
    """清洗表格内超链接地址，仅保留安全协议或相对链接。"""
    normalized_href = html_lib.unescape(href).strip()
    if not normalized_href:
        return ""

    if normalized_href.lower().startswith(("javascript:", "data:", "vbscript:")):
        return ""

    parsed = urlparse(normalized_href)
    scheme = parsed.scheme.lower() if parsed.scheme else ""
    if scheme and scheme not in {"http", "https", "mailto", "ftp"}:
        return ""

    return html_lib.escape(normalized_href, quote=True)


def clean_table_html(html: str) -> str:
    """
    清洗表格HTML，只保留对表格结构表示有用的信息。

    保留的属性：
    - colspan: 列合并
    - rowspan: 行合并
    - a.href: 表格内超链接
    - img.src/alt/width/height: 表格内图片

    清洗的内容：
    - 移除所有style属性
    - 移除所有class属性
    - 移除border等其他属性
    - 保持表格结构标签（table, thead, tbody, tr, th, td等）

    Args:
        html: 原始表格HTML字符串

    Returns:
        清洗后的HTML字符串
    """
    if not html:
        return ""

    # 需要保留的属性（对表格结构有用）
    preserved_attrs = {'colspan', 'rowspan'}
    # img 标签需要额外保留的属性（内联 base64 图片内容）
    img_preserved_attrs = {'src', 'alt', 'width', 'height'}
    # a 标签只保留清洗后的 href，避免表格超链接在中间层被清掉。
    anchor_preserved_attrs = {'href'}

    def clean_tag(match):
        """清洗单个标签，只保留结构相关的属性"""
        full_tag = match.group(0)
        tag_name = match.group(1).lower()

        # 先保留复选框的可见状态，避免清洗属性后丢失勾选信息。
        if tag_name == "input":
            attrs = {
                key.lower(): quoted or single or raw.rstrip("/")
                for key, quoted, single, raw in re.findall(
                    r"""\s+([\w:-]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+)))?""", full_tag
                )
            }
            if attrs.get("type", "").lower() == "checkbox":
                return "[x]" if "checked" in attrs else "[ ]"

        # 自闭合标签的处理
        is_self_closing = full_tag.rstrip().endswith('/>')

        # img 标签额外保留图片相关属性（如内联 base64 src）
        current_preserved = preserved_attrs | (img_preserved_attrs if tag_name == 'img' else set())
        current_preserved |= anchor_preserved_attrs if tag_name == 'a' else set()

        # 提取需要保留的属性
        kept_attrs = []

        # 匹配所有属性: attr="value" 或 attr='value' 或 attr=value 或单独的attr
        attr_pattern = r'(\w+)\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|(\S+))|(\w+)(?=\s|>|/>)'
        for attr_match in re.finditer(attr_pattern, full_tag):
            if attr_match.group(5):
                # 单独的属性（如 disabled），跳过
                continue

            attr_name = attr_match.group(1)
            if attr_name is None:
                continue
            attr_name = attr_name.lower()
            attr_value = attr_match.group(2) or attr_match.group(3) or attr_match.group(4) or ""

            # 只保留指定属性（表格结构属性，img 标签还额外保留图片内容属性）
            if tag_name == "a" and attr_name == "href":
                attr_value = _sanitize_table_hyperlink_href(attr_value)
                if not attr_value:
                    continue

            if attr_name in current_preserved:
                kept_attrs.append(f'{attr_name}="{attr_value}"')

        # 重建标签
        if kept_attrs:
            attrs_str = ' ' + ' '.join(kept_attrs)
        else:
            attrs_str = ''

        if is_self_closing:
            return f'<{tag_name}{attrs_str}/>'
        else:
            return f'<{tag_name}{attrs_str}>'

    # 匹配开始标签（包括自闭合标签），捕获标签名
    # 匹配 <tagname ...> 或 <tagname .../>
    tag_pattern = r'<(\w+)(?:\s+[^>]*)?\s*/?>'

    result = re.sub(tag_pattern, clean_tag, html)

    return result


def isolated_formula_clean(txt):
    latex = txt[:]
    if latex.startswith("\\["): latex = latex[2:]
    if latex.endswith("\\]"): latex = latex[:-2]
    latex = latex.strip()
    return latex


def code_content_clean(content):
    """清理代码内容，移除Markdown代码块的开始和结束标记"""
    if not content:
        return ""

    lines = content.splitlines()
    start_idx = 0
    end_idx = len(lines)

    # 处理开头的三个反引号
    if lines and lines[0].startswith("```"):
        start_idx = 1

    # 处理结尾的三个反引号
    if lines and end_idx > start_idx and lines[end_idx - 1].strip() == "```":
        end_idx -= 1

    # 只有在有内容时才进行join操作
    if start_idx < end_idx:
        return "\n".join(lines[start_idx:end_idx]).strip()
    return ""


def __tie_up_category_by_index(blocks, subject_block_type, object_block_type, *, ordered_blocks=None):
    """基于index的主客体关联包装函数"""
    # 定义获取主体和客体对象的函数
    def get_subjects():
        return list(
            map(
                lambda x: {"lines": x["lines"], "index": x["index"]},
                filter(
                    lambda x: x["type"] == subject_block_type,
                    blocks,
                ),
            )
        )

    def get_objects():
        return list(
            map(
                lambda x: {"lines": x["lines"], "index": x["index"]},
                filter(
                    lambda x: x["type"] == object_block_type,
                    blocks,
                ),
            )
        )

    # 调用通用方法
    return tie_up_category_by_index(
        get_subjects,
        get_objects,
        object_block_type=object_block_type,
        include_bbox=False,
        ordered_blocks=ordered_blocks,
    )


def get_type_blocks(blocks, block_type: Literal["image", "table", "chart"], *, ordered_blocks=None):
    with_captions = __tie_up_category_by_index(
        blocks, f"{block_type}_body", f"{block_type}_caption", ordered_blocks=ordered_blocks
    )
    ret = []
    for v in with_captions:
        record = {
            f"{block_type}_body": v["sub_bbox"],
            f"{block_type}_caption_list": v["obj_bboxes"],
        }
        ret.append(record)
    return ret


def fix_two_layer_blocks(blocks, fix_type: Literal["image", "table", "chart"], *, ordered_blocks=None):
    need_fix_blocks = get_type_blocks(blocks, fix_type, ordered_blocks=ordered_blocks)
    fixed_blocks = []
    not_include_blocks = []
    processed_indices = set()

    # 将每个block的caption_list中不连续index的元素提出来作为普通block处理
    for block in need_fix_blocks:
        caption_list = block[f"{fix_type}_caption_list"]
        body_index = block[f"{fix_type}_body"]["index"]

        # 处理caption_list (从body往前看,caption在body之前)
        if caption_list:
            # 按index降序排列,从最接近body的开始检查
            caption_list.sort(key=lambda x: x["index"], reverse=True)
            filtered_captions = [caption_list[0]]
            for i in range(1, len(caption_list)):
                prev_index = caption_list[i - 1]["index"]
                curr_index = caption_list[i]["index"]

                # 检查是否连续
                if curr_index == prev_index - 1:
                    filtered_captions.append(caption_list[i])
                else:
                    # 检查gap中是否只有body_index
                    gap_indices = set(range(curr_index + 1, prev_index))
                    if gap_indices == {body_index}:
                        # gap中只有body_index,不算真正的gap
                        filtered_captions.append(caption_list[i])
                    else:
                        # 出现真正的gap,后续所有caption都作为普通block
                        not_include_blocks.extend(caption_list[i:])
                        break
            # 恢复升序
            filtered_captions.reverse()
            block[f"{fix_type}_caption_list"] = filtered_captions

    # 构建两层结构blocks
    for block in need_fix_blocks:
        body = block[f"{fix_type}_body"]
        caption_list = block[f"{fix_type}_caption_list"]

        body["type"] = f"{fix_type}_body"
        for caption in caption_list:
            caption["type"] = f"{fix_type}_caption"
            processed_indices.add(caption["index"])

        processed_indices.add(body["index"])

        two_layer_block = {
            "type": fix_type,
            "blocks": [body],
            "index": body["index"],
        }
        two_layer_block["blocks"].extend([*caption_list])
        # 对blocks按index排序
        two_layer_block["blocks"].sort(key=lambda x: x["index"])

        fixed_blocks.append(two_layer_block)

    # 添加未处理的blocks
    for block in blocks:
        block.pop("type", None)
        if block["index"] not in processed_indices and block not in not_include_blocks:
            not_include_blocks.append(block)

    return fixed_blocks, not_include_blocks


_ENGLISH_TABLE_CAPTION_PREFIX = re.compile(
    r"^(?i:table|tab\.?)(?:\s*(?P<colon>[:：])|\s+(?:\d+[A-Z]?(?:[.\-]\d+[A-Z]?)*|"
    r"[IVXLCDM]+(?:[.\-]\d+[A-Z]?)*|"
    r"[A-Z](?:[.\-]?\d+[A-Z]?(?:[.\-]\d+[A-Z]?)*)?)(?=$|[\s:：.\-—]))"
)


def _is_table_caption_prefix(text: str) -> bool:
    """识别带编号或分隔符的中英文表题，排除“表明”等正文开头。"""
    text = text.strip()
    return (
        re.match(r"^表(?:\s*[\d一二三四五六七八九十百千IVXLCDM]+|\s+\S|[:：])", text) is not None
        or _ENGLISH_TABLE_CAPTION_PREFIX.match(text) is not None
    )


def _is_likely_footnote_text(text: str) -> bool:
    """识别注释、来源和常见脚注编号，避免将其当作表题或单位行。"""
    return (
        re.match(
            r"^(?:(?:注|备注|附注|说明|资料来源|数据来源|信息来源|来源|notes?|(?:data\s+)?sources?)"
            r"\s*[\d一二三四五六七八九十①-⑩]?\s*[:：.、)]"
            r"|[*†‡※]|\(\d+\)|（\d+）|[①-⑩]|\d+[.、)])",
            text.strip(),
            re.IGNORECASE,
        )
        is not None
    )


def _is_table_unit_line(text: str) -> bool:
    """仅将简短独立的单位说明作为表题附行。"""
    text = text.strip()
    return (
        0 < len(text) <= 40
        and "\n" not in text
        and not text.endswith("。")
        and not _is_likely_footnote_text(text)
        and re.search(r"(?:(?:金额|货币|数量)?单位|units?)\s*[:：]", text, re.IGNORECASE) is not None
    )


def _is_no_bbox_table_title_text(text: str) -> bool:
    """从无坐标的普通文本中排除表格引用、引导句和多句正文。"""
    text = text.strip()
    if not _is_table_caption_prefix(text) or "\n" in text or text.endswith((":", "：")) or "。" in text:
        return False
    prefix = _ENGLISH_TABLE_CAPTION_PREFIX.match(text)
    if not prefix:
        return True
    rest = text[prefix.end():].lstrip()
    if rest.startswith((":", "：", ".", "-", "—")):
        rest = rest[1:].lstrip()
    elif not prefix.group("colon") and re.match(r"[a-z]", rest):
        return False
    return re.search(r"[.!?]\s+[A-Z]", rest) is None


def _office_block_plain_text(block: dict) -> str:
    content = block.get("content", "")
    if isinstance(content, list):
        return inline_span_plain_text(content)
    return content if isinstance(content, str) else ""


def _is_no_bbox_table_title(block: dict) -> bool:
    block_type = block.get("type")
    return block_type in {"caption", "table_caption"} or (
        block_type == "text" and _is_no_bbox_table_title_text(_office_block_plain_text(block))
    )


def _table_title_start_above(blocks: list[dict], table_pos: int) -> int | None:
    """查找紧贴表格上方的标题起点，允许标题与表格之间有一行单位。"""
    if table_pos == 0:
        return None
    above = blocks[table_pos - 1]
    if _is_no_bbox_table_title(above):
        title_pos = table_pos - 1
    elif (
        table_pos >= 2
        and above.get("type") == "text"
        and _is_table_unit_line(_office_block_plain_text(above))
        and _is_no_bbox_table_title(blocks[table_pos - 2])
    ):
        title_pos = table_pos - 2
    else:
        return None
    if (
        blocks[title_pos].get("type") == "caption"
        and title_pos > 0
        and blocks[title_pos - 1].get("type") in {"image", "chart"}
        and not _is_no_bbox_table_title_text(_office_block_plain_text(blocks[title_pos]))
    ):
        return None
    return title_pos


def _has_table_title_below(blocks: list[dict], table_pos: int) -> bool:
    return table_pos + 1 < len(blocks) and _is_no_bbox_table_title(blocks[table_pos + 1])


def _fallback_no_bbox_table_captions(blocks: list[dict]) -> None:
    """按连续表格两端的标题和表前单位行确定整组表题方向并提升文本行。"""
    table_positions = [pos for pos, block in enumerate(blocks) if block.get("type") == "table"]
    if not table_positions:
        return
    starts = [_table_title_start_above(blocks, pos) for pos in table_positions]
    first = 0
    for last, table_pos in enumerate(table_positions):
        if last + 1 < len(table_positions) and starts[last + 1] == table_pos + 1:
            continue
        has_unit = any(starts[i] == table_positions[i] - 2 for i in range(first, last + 1))
        caption_below = starts[first] is None and not has_unit and _has_table_title_below(blocks, table_pos)
        for i in range(first, last + 1):
            pos = table_positions[i]
            if caption_below:
                target_range = range(pos + 1, min(pos + 2, len(blocks)))
            elif starts[i] is not None:
                target_range = range(starts[i], pos)
            else:
                continue
            for idx in target_range:
                if blocks[idx].get("type") in {"text", "caption"}:
                    updated = blocks[idx].copy()
                    updated["type"] = "table_caption"
                    blocks[idx] = updated
        first = last + 1


def classify_caption_blocks(page_blocks: list) -> list:
    """
    对page_blocks中的caption块进行分类，将其分类为image_caption、table_caption或chart_caption。
    结合 DocVortex #5909 规则处理连续表格的上下表题方向与表前单位行提升。
    """
    if not page_blocks:
        return page_blocks

    blocks = list(page_blocks)
    available_types = ("table", "image", "chart")
    image_caption_prefixes = ("图", "fig")
    chart_caption_prefixes = ("图", "fig", "chart")
    n = len(blocks)

    # 第一步：连续表格推断表题在上/在下并提升表题和单位行；图片/图表按原有前缀规则处理后置文本。
    _fallback_no_bbox_table_captions(blocks)
    for i, block in enumerate(blocks):
        block_type = block.get("type")
        if block_type not in ("image", "chart") or i + 1 >= n:
            continue
        next_block = blocks[i + 1]
        if next_block.get("type") != "text":
            continue
        content = _office_block_plain_text(next_block).strip().lower()
        prefixes = image_caption_prefixes if block_type == "image" else chart_caption_prefixes
        if any(content.startswith(prefix) for prefix in prefixes):
            updated = next_block.copy()
            updated["type"] = "caption"
            blocks[i + 1] = updated

    # 第二步：处理caption块的分类
    result_blocks = []

    for i, block in enumerate(blocks):
        if block.get("type") != "caption":
            result_blocks.append(block)
            continue

        prev_parent_type = None
        j = i - 1
        while j >= 0:
            prev_block_type = blocks[j].get("type")
            if prev_block_type in available_types:
                prev_parent_type = prev_block_type
                break
            elif prev_block_type == "caption":
                j -= 1
            else:
                break

        next_parent_type = None
        k = i + 1
        while k < n:
            next_block_type = blocks[k].get("type")
            if next_block_type in available_types:
                next_parent_type = next_block_type
                break
            elif next_block_type == "caption":
                k += 1
            else:
                break

        new_block = block.copy()
        if prev_parent_type:
            new_block["type"] = f"{prev_parent_type}_caption"
        elif next_parent_type:
            new_block["type"] = f"{next_parent_type}_caption"
        else:
            new_block["type"] = "text"

        result_blocks.append(new_block)

    return result_blocks
