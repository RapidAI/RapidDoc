"""DOCX 纯原生两级分页模块：精确 XML 分页信号优先，缺失软分页缓存时按版面几何与 app.Pages 校准兜底。"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import math
from typing import Any, Optional
import zipfile
from lxml import etree

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
_MC_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"
_M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
_V_NS = "urn:schemas-microsoft-com:vml"

_W = f"{{{_W_NS}}}"
_WP = f"{{{_WP_NS}}}"
_MC = f"{{{_MC_NS}}}"
_M = f"{{{_M_NS}}}"
_V = f"{{{_V_NS}}}"

_TAG_P = f"{_W}p"
_TAG_PPR = f"{_W}pPr"
_TAG_PSTYLE = f"{_W}pStyle"
_TAG_RPR = f"{_W}rPr"
_TAG_SZ = f"{_W}sz"
_TAG_SZ_CS = f"{_W}szCs"
_TAG_SPACING = f"{_W}spacing"
_TAG_PAGE_BREAK_BEFORE = f"{_W}pageBreakBefore"
_TAG_BR = f"{_W}br"
_TAG_LRPB = f"{_W}lastRenderedPageBreak"
_TAG_SECT_PR = f"{_W}sectPr"
_TAG_TYPE = f"{_W}type"
_TAG_PG_SZ = f"{_W}pgSz"
_TAG_PG_MAR = f"{_W}pgMar"
_TAG_COLS = f"{_W}cols"
_TAG_T = f"{_W}t"
_TAG_TAB = f"{_W}tab"
_TAG_CR = f"{_W}cr"
_TAG_DRAWING = f"{_W}drawing"
_TAG_PICT = f"{_W}pict"
_TAG_OBJECT = f"{_W}object"
_TAG_TXBX_CONTENT = f"{_W}txbxContent"
_TAG_VANISH = f"{_W}vanish"
_TAG_TBL = f"{_W}tbl"
_TAG_TBL_GRID = f"{_W}tblGrid"
_TAG_GRID_COL = f"{_W}gridCol"
_TAG_TR = f"{_W}tr"
_TAG_TR_PR = f"{_W}trPr"
_TAG_TR_HEIGHT = f"{_W}trHeight"
_TAG_TC = f"{_W}tc"
_TAG_EXTENT = f"{_WP}extent"
_TAG_FALLBACK = f"{_MC}Fallback"
_TAG_OMATH = f"{_M}oMath"
_TAG_OMATH_PARA = f"{_M}oMathPara"
_TAG_V_TEXTBOX = f"{_V}textbox"

_ATTR_VAL = f"{_W}val"
_ATTR_TYPE = f"{_W}type"
_ATTR_W = f"{_W}w"
_ATTR_H = f"{_W}h"
_ATTR_TOP = f"{_W}top"
_ATTR_BOTTOM = f"{_W}bottom"
_ATTR_LEFT = f"{_W}left"
_ATTR_RIGHT = f"{_W}right"
_ATTR_NUM = f"{_W}num"
_ATTR_BEFORE = f"{_W}before"
_ATTR_AFTER = f"{_W}after"
_ATTR_LINE = f"{_W}line"
_ATTR_LINE_RULE = f"{_W}lineRule"
_ATTR_STYLE_ID = f"{_W}styleId"

_CONTENT_TAGS = frozenset({
    _TAG_T,
    _TAG_DRAWING,
    _TAG_PICT,
    _TAG_OBJECT,
    _TAG_OMATH,
    _TAG_OMATH_PARA,
})
_SKIP_SUBTREE_TAGS = frozenset({_TAG_TXBX_CONTENT, _TAG_V_TEXTBOX, _TAG_FALLBACK})
_FALSE_VALS = frozenset({"0", "false", "off"})

# A4 默认版心尺寸（pt）
DEFAULT_PAGE_WIDTH_PT = 595.3
DEFAULT_PAGE_HEIGHT_PT = 841.9
DEFAULT_MARGIN_LR_PT = 90.0
DEFAULT_MARGIN_TB_PT = 72.0


def _parse_int(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    s = value.strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def _ooxml_bool_on(element: Any) -> bool:
    """OOXML 开关元素缺省 val 表示 True，显式 0/false/off 表示 False。"""
    val = element.get(_ATTR_VAL)
    if val is None:
        return True
    return val.strip().lower() not in _FALSE_VALS


def read_app_page_count(docx_bytes: Optional[bytes]) -> Optional[int]:
    """从 docProps/app.xml 读取 Word/WPS 写入的总页数元数据。"""
    if not docx_bytes:
        return None
    try:
        with zipfile.ZipFile(BytesIO(docx_bytes)) as zf:
            if "docProps/app.xml" not in zf.namelist():
                return None
            raw = zf.read("docProps/app.xml")
        root = etree.fromstring(raw)
        for node in root.iter():
            tag = node.tag
            if isinstance(tag, str) and (tag == "Pages" or tag.endswith("}Pages")):
                pages = _parse_int(node.text)
                if pages is not None and pages > 0:
                    return pages
    except Exception:
        return None
    return None


@dataclass(frozen=True)
class SectionGeometry:
    """单个 Word 分节的有效版心尺寸（单位 pt）。"""

    content_width_pt: float = DEFAULT_PAGE_WIDTH_PT - 2 * DEFAULT_MARGIN_LR_PT
    content_height_pt: float = DEFAULT_PAGE_HEIGHT_PT - 2 * DEFAULT_MARGIN_TB_PT
    columns: int = 1

    @property
    def page_capacity_pt(self) -> float:
        return max(120.0, self.content_height_pt * max(1, self.columns))

    @property
    def column_width_pt(self) -> float:
        return max(72.0, self.content_width_pt / max(1, self.columns))


def extract_section_geometry(sect_pr: Any, fallback: Optional[SectionGeometry] = None) -> SectionGeometry:
    """从 w:sectPr 提取页面宽高、页边距与分栏信息。"""
    base = fallback or SectionGeometry()
    if sect_pr is None:
        return base

    pg_w = DEFAULT_PAGE_WIDTH_PT
    pg_h = DEFAULT_PAGE_HEIGHT_PT
    pg_sz = sect_pr.find(_TAG_PG_SZ)
    if pg_sz is not None:
        w_tw = _parse_int(pg_sz.get(_ATTR_W))
        h_tw = _parse_int(pg_sz.get(_ATTR_H))
        if w_tw and w_tw >= 1440:
            pg_w = w_tw / 20.0
        if h_tw and h_tw >= 1440:
            pg_h = h_tw / 20.0

    mar_l = DEFAULT_MARGIN_LR_PT
    mar_r = DEFAULT_MARGIN_LR_PT
    mar_t = DEFAULT_MARGIN_TB_PT
    mar_b = DEFAULT_MARGIN_TB_PT
    pg_mar = sect_pr.find(_TAG_PG_MAR)
    if pg_mar is not None:
        for attr, name in (
            (_ATTR_LEFT, "l"),
            (_ATTR_RIGHT, "r"),
            (_ATTR_TOP, "t"),
            (_ATTR_BOTTOM, "b"),
        ):
            v = _parse_int(pg_mar.get(attr))
            if v is not None:
                pt = abs(v) / 20.0
                if name == "l":
                    mar_l = pt
                elif name == "r":
                    mar_r = pt
                elif name == "t":
                    mar_t = pt
                elif name == "b":
                    mar_b = pt

    cols = 1
    cols_el = sect_pr.find(_TAG_COLS)
    if cols_el is not None:
        c_num = _parse_int(cols_el.get(_ATTR_NUM))
        if c_num and 1 <= c_num <= 12:
            cols = c_num

    content_w = pg_w - mar_l - mar_r
    content_h = pg_h - mar_t - mar_b
    if content_w < 72.0:
        content_w = base.content_width_pt
    if content_h < 120.0:
        content_h = base.content_height_pt
    return SectionGeometry(content_width_pt=content_w, content_height_pt=content_h, columns=cols)


def extract_section_geometries(body: Any) -> list[SectionGeometry]:
    """按文档顺序提取每个非连续分节的版心几何，供几何估算使用。"""
    geoms: list[SectionGeometry] = []
    last = SectionGeometry()
    for sect_pr in body.iter(_TAG_SECT_PR):
        last = extract_section_geometry(sect_pr, fallback=last)
        geoms.append(last)
    return geoms or [last]


@dataclass(frozen=True)
class _SpacingSpec:
    before_pt: Optional[float] = None
    after_pt: Optional[float] = None
    line: Optional[int] = None
    line_rule: Optional[str] = None


def _parse_spacing(p_pr: Any) -> Optional[_SpacingSpec]:
    if p_pr is None:
        return None
    sp = p_pr.find(_TAG_SPACING)
    if sp is None:
        return None
    before_tw = _parse_int(sp.get(_ATTR_BEFORE))
    after_tw = _parse_int(sp.get(_ATTR_AFTER))
    line_val = _parse_int(sp.get(_ATTR_LINE))
    line_rule = sp.get(_ATTR_LINE_RULE)
    return _SpacingSpec(
        before_pt=(abs(before_tw) / 20.0) if before_tw is not None else None,
        after_pt=(abs(after_tw) / 20.0) if after_tw is not None else None,
        line=line_val,
        line_rule=line_rule,
    )


def _parse_font_sz_pt(r_pr: Any) -> Optional[float]:
    if r_pr is None:
        return None
    sz = r_pr.find(_TAG_SZ)
    if sz is None:
        sz = r_pr.find(_TAG_SZ_CS)
    if sz is None:
        return None
    half_pts = _parse_int(sz.get(_ATTR_VAL))
    if half_pts and 2 <= half_pts <= 400:
        return half_pts / 2.0
    return None


class DocxPaginationStyleIndex:
    """从 styles.xml 预构建轻量样式索引，用于解析段前分页、字号与行距继承链。"""

    def __init__(self, styles_element: Any) -> None:
        self.default_sz_pt: float = 10.5
        self.default_spacing: _SpacingSpec = _SpacingSpec()
        self._based_on: dict[str, str] = {}
        self._own_pbb: dict[str, bool] = {}
        self._own_sz: dict[str, float] = {}
        self._own_spacing: dict[str, _SpacingSpec] = {}
        self._pbb_cache: dict[str, bool] = {}
        self._sz_cache: dict[str, float] = {}
        self._spacing_cache: dict[str, _SpacingSpec] = {}

        if styles_element is None:
            return

        doc_defaults = styles_element.find(f"{_W}docDefaults")
        if doc_defaults is not None:
            r_def = doc_defaults.find(f"{_W}rPrDefault/{_W}rPr")
            sz = _parse_font_sz_pt(r_def)
            if sz is not None:
                self.default_sz_pt = sz
            p_def = doc_defaults.find(f"{_W}pPrDefault/{_W}pPr")
            sp = _parse_spacing(p_def)
            if sp is not None:
                self.default_spacing = sp

        for style in styles_element.findall(f"{_W}style"):
            sid = style.get(_ATTR_STYLE_ID)
            if not sid:
                continue
            based = style.find(f"{_W}basedOn")
            if based is not None:
                parent_id = based.get(_ATTR_VAL)
                if parent_id:
                    self._based_on[sid] = parent_id
            p_pr = style.find(_TAG_PPR)
            if p_pr is not None:
                pbb = p_pr.find(_TAG_PAGE_BREAK_BEFORE)
                if pbb is not None:
                    self._own_pbb[sid] = _ooxml_bool_on(pbb)
                sp = _parse_spacing(p_pr)
                if sp is not None:
                    self._own_spacing[sid] = sp
            r_pr = style.find(_TAG_RPR)
            sz = _parse_font_sz_pt(r_pr)
            if sz is not None:
                self._own_sz[sid] = sz

    def _style_id_of(self, p_element: Any) -> Optional[str]:
        p_pr = p_element.find(_TAG_PPR)
        if p_pr is None:
            return None
        ps = p_pr.find(_TAG_PSTYLE)
        return ps.get(_ATTR_VAL) if ps is not None else None

    def style_page_break_before(self, style_id: Optional[str]) -> bool:
        if not style_id:
            return False
        if style_id in self._pbb_cache:
            return self._pbb_cache[style_id]
        cur: Optional[str] = style_id
        seen: set[str] = set()
        result = False
        while cur and cur not in seen:
            seen.add(cur)
            if cur in self._own_pbb:
                result = self._own_pbb[cur]
                break
            cur = self._based_on.get(cur)
        self._pbb_cache[style_id] = result
        return result

    def paragraph_page_break_before(self, p_element: Any) -> bool:
        """判断段落是否启用了段前分页（段内 pPr 优先，否则沿 styles.xml 继承链查询）。"""
        p_pr = p_element.find(_TAG_PPR)
        if p_pr is not None:
            pbb = p_pr.find(_TAG_PAGE_BREAK_BEFORE)
            if pbb is not None:
                return _ooxml_bool_on(pbb)
        return self.style_page_break_before(self._style_id_of(p_element))

    def style_font_size_pt(self, style_id: Optional[str]) -> float:
        if not style_id:
            return self.default_sz_pt
        if style_id in self._sz_cache:
            return self._sz_cache[style_id]
        cur: Optional[str] = style_id
        seen: set[str] = set()
        result = self.default_sz_pt
        while cur and cur not in seen:
            seen.add(cur)
            if cur in self._own_sz:
                result = self._own_sz[cur]
                break
            cur = self._based_on.get(cur)
        self._sz_cache[style_id] = result
        return result

    def style_spacing(self, style_id: Optional[str]) -> _SpacingSpec:
        if not style_id:
            return self.default_spacing
        if style_id in self._spacing_cache:
            return self._spacing_cache[style_id]
        chain: list[_SpacingSpec] = []
        cur: Optional[str] = style_id
        seen: set[str] = set()
        while cur and cur not in seen:
            seen.add(cur)
            if cur in self._own_spacing:
                chain.append(self._own_spacing[cur])
            cur = self._based_on.get(cur)
        chain.append(self.default_spacing)
        before_pt = next((s.before_pt for s in chain if s.before_pt is not None), None)
        after_pt = next((s.after_pt for s in chain if s.after_pt is not None), None)
        line = next((s.line for s in chain if s.line is not None), None)
        line_rule = next((s.line_rule for s in chain if s.line_rule is not None), None)
        spec = _SpacingSpec(before_pt=before_pt, after_pt=after_pt, line=line, line_rule=line_rule)
        self._spacing_cache[style_id] = spec
        return spec


@dataclass(frozen=True)
class ParagraphBreakInfo:
    """单个段落的分页信号分解（按正文内容前后区分，避免段中换页把前段推走）。"""

    page_break_before: bool = False
    lrpb_before: bool = False
    lrpb_after: int = 0
    br_before: int = 0
    br_after: int = 0
    has_lrpb: bool = False
    has_visible_content: bool = False


def analyze_paragraph_breaks(p_element: Any, style_index: DocxPaginationStyleIndex) -> ParagraphBreakInfo:
    """按文档顺序扫描段落内的分页信号，跳过文本框和 mc:Fallback 子树。"""
    pbb = style_index.paragraph_page_break_before(p_element)
    seen_content = False
    lrpb_before = False
    lrpb_after = 0
    br_before = 0
    br_after = 0

    stack: list[Any] = list(reversed(p_element))
    while stack:
        node = stack.pop()
        tag = node.tag
        if not isinstance(tag, str) or tag in _SKIP_SUBTREE_TAGS or tag == _TAG_PPR:
            continue
        if tag == _TAG_LRPB:
            if not seen_content:
                lrpb_before = True
            else:
                lrpb_after += 1
            continue
        if tag == _TAG_BR:
            if node.get(_ATTR_TYPE) == "page":
                if not seen_content:
                    br_before += 1
                else:
                    br_after += 1
            continue
        if tag in _CONTENT_TAGS:
            if tag == _TAG_T:
                if node.text and node.text.strip():
                    seen_content = True
            else:
                seen_content = True
        children = list(node)
        if children:
            stack.extend(reversed(children))

    # 纯空段落里的唯一分页符统一视作段后换页，保持和 Word 空段分页符一致
    if not seen_content and br_before > 0:
        br_after += br_before
        br_before = 0

    return ParagraphBreakInfo(
        page_break_before=pbb,
        lrpb_before=lrpb_before,
        lrpb_after=lrpb_after,
        br_before=br_before,
        br_after=br_after,
        has_lrpb=lrpb_before or lrpb_after > 0,
        has_visible_content=seen_content,
    )


def _count_cell_breaks(tc: Any) -> tuple[int, int]:
    """统计单个单元格内（忽略文本框与 mc:Fallback）的 lrpb 与硬分页符数量。"""
    lrpb = 0
    br_page = 0
    stack: list[Any] = list(reversed(tc))
    while stack:
        node = stack.pop()
        tag = node.tag
        if not isinstance(tag, str) or tag in _SKIP_SUBTREE_TAGS:
            continue
        if tag == _TAG_LRPB:
            lrpb += 1
            continue
        if tag == _TAG_BR and node.get(_ATTR_TYPE) == "page":
            br_page += 1
            continue
        children = list(node)
        if children:
            stack.extend(reversed(children))
    return lrpb, br_page


@dataclass(frozen=True)
class TableBreakInfo:
    """顶层表格的分页信号：整表不拆块，仅记录表前换页与表内跨越页数。"""

    leading_lrpb: bool = False
    leading_br: bool = False
    spanned_breaks: int = 0
    has_lrpb: bool = False


def analyze_table_breaks(tbl_element: Any) -> TableBreakInfo:
    """按表格行去重统计跨页数（同行多列各自出现的 lrpb 取最大值，避免重复计数）。"""
    leading_lrpb = False
    leading_br = False
    spanned = 0
    has_lrpb = False

    rows = tbl_element.findall(_TAG_TR)
    for row_idx, tr in enumerate(rows):
        row_lrpb = 0
        row_br = 0
        for tc in tr.findall(_TAG_TC):
            c_lrpb, c_br = _count_cell_breaks(tc)
            if c_lrpb > row_lrpb:
                row_lrpb = c_lrpb
            if c_br > row_br:
                row_br = c_br
        if row_lrpb > 0:
            has_lrpb = True
        if row_idx == 0:
            if row_lrpb > 0:
                leading_lrpb = True
                if row_lrpb > 1:
                    spanned += row_lrpb - 1
            elif row_br > 0:
                leading_br = True
                if row_br > 1:
                    spanned += row_br - 1
        else:
            row_breaks = max(row_lrpb, row_br)
            spanned += row_breaks

    return TableBreakInfo(
        leading_lrpb=leading_lrpb,
        leading_br=leading_br,
        spanned_breaks=spanned,
        has_lrpb=has_lrpb,
    )


def _visual_text_width_pt(text: str, sz_pt: float) -> float:
    """估算文本视觉宽度（CJK ≈ 1.0*sz，ASCII ≈ 0.55*sz）。"""
    total = 0.0
    ascii_w = sz_pt * 0.55
    for ch in text:
        if ch == "\t":
            total += sz_pt * 2.0
        elif ord(ch) > 127:
            total += sz_pt
        else:
            total += ascii_w
    return total


def estimate_paragraph_height_pt(
    p_element: Any,
    style_index: DocxPaginationStyleIndex,
    geom: SectionGeometry,
    *,
    width_override_pt: Optional[float] = None,
) -> float:
    """估算单个段落在页面上的垂直占用高度（单位 pt）。"""
    col_w = max(36.0, width_override_pt if width_override_pt is not None else geom.column_width_pt)
    p_pr = p_element.find(_TAG_PPR)
    style_id = None
    if p_pr is not None:
        ps = p_pr.find(_TAG_PSTYLE)
        if ps is not None:
            style_id = ps.get(_ATTR_VAL)

    base_sz = style_index.style_font_size_pt(style_id)
    style_sp = style_index.style_spacing(style_id)
    own_sp = _parse_spacing(p_pr)

    before_pt = (own_sp.before_pt if own_sp and own_sp.before_pt is not None else style_sp.before_pt) or 0.0
    after_pt = (own_sp.after_pt if own_sp and own_sp.after_pt is not None else style_sp.after_pt) or 0.0
    line_val = own_sp.line if own_sp and own_sp.line is not None else style_sp.line
    line_rule = own_sp.line_rule if own_sp and own_sp.line_rule is not None else style_sp.line_rule

    # 遍历段落文本、显式换行、字号、图片高度与公式（跳过文本框和 Fallback）
    max_sz = base_sz
    line_widths: list[float] = [0.0]
    img_h_pt = 0.0
    has_formula = False
    has_any_text = False

    stack: list[Any] = list(reversed(p_element))
    cur_run_sz = base_sz
    while stack:
        node = stack.pop()
        tag = node.tag
        if not isinstance(tag, str) or tag in _SKIP_SUBTREE_TAGS or tag == _TAG_PPR:
            continue
        if tag == f"{_W}r":
            r_pr = node.find(_TAG_RPR)
            if r_pr is not None:
                if r_pr.find(_TAG_VANISH) is not None and _ooxml_bool_on(r_pr.find(_TAG_VANISH)):
                    continue
                r_sz = _parse_font_sz_pt(r_pr)
                cur_run_sz = r_sz if r_sz is not None else base_sz
                if cur_run_sz > max_sz:
                    max_sz = cur_run_sz
            else:
                cur_run_sz = base_sz
        elif tag == _TAG_T:
            t = node.text or ""
            if t:
                has_any_text = True
                line_widths[-1] += _visual_text_width_pt(t, cur_run_sz)
        elif tag == _TAG_TAB:
            line_widths[-1] += cur_run_sz * 2.0
        elif tag == _TAG_CR or (tag == _TAG_BR and node.get(_ATTR_TYPE) not in ("page", "column")):
            line_widths.append(0.0)
        elif tag == _TAG_EXTENT:
            cy = _parse_int(node.get("cy"))
            if cy and cy > 0:
                img_h_pt += min(geom.content_height_pt, cy / 12700.0)
        elif tag in (_TAG_OMATH, _TAG_OMATH_PARA):
            has_formula = True
            line_widths[-1] += cur_run_sz * 6.0
            continue
        children = list(node)
        if children:
            stack.extend(reversed(children))

    total_lines = 0
    for lw in line_widths:
        total_lines += max(1, math.ceil(lw / col_w)) if lw > 0 else 1
    if not has_any_text and not has_formula and img_h_pt <= 0.0:
        total_lines = 1

    if line_val and line_val > 0:
        if line_rule in ("exact", "atLeast"):
            line_h = max(max_sz, line_val / 20.0)
        else:
            line_h = max(max_sz * 1.15, max_sz * 1.28 * (line_val / 240.0))
    else:
        line_h = max_sz * 1.45

    if has_formula:
        line_h = max(line_h, max_sz * 1.9)

    body_h = max(total_lines * line_h, img_h_pt)
    return max(4.0, before_pt + after_pt + body_h)


def estimate_table_height_pt(
    tbl_element: Any,
    style_index: DocxPaginationStyleIndex,
    geom: SectionGeometry,
) -> float:
    """估算顶层表格在页面上的总占用高度（单位 pt）。"""
    col_widths: list[float] = []
    tbl_grid = tbl_element.find(_TAG_TBL_GRID)
    if tbl_grid is not None:
        for grid_col in tbl_grid.findall(_TAG_GRID_COL):
            w_tw = _parse_int(grid_col.get(_ATTR_W))
            if w_tw and w_tw > 0:
                col_widths.append(w_tw / 20.0)

    total_h = 0.0
    for tr in tbl_element.findall(_TAG_TR):
        explicit_h = 0.0
        tr_pr = tr.find(_TAG_TR_PR)
        if tr_pr is not None:
            tr_h_el = tr_pr.find(_TAG_TR_HEIGHT)
            if tr_h_el is not None:
                val = _parse_int(tr_h_el.get(_ATTR_VAL))
                if val and val > 0:
                    explicit_h = min(geom.content_height_pt, val / 20.0)

        tcs = tr.findall(_TAG_TC)
        fallback_col_w = geom.column_width_pt / max(1, len(tcs))
        max_cell_h = 16.0
        for ci, tc in enumerate(tcs):
            cw = col_widths[ci] if ci < len(col_widths) else fallback_col_w
            cw = max(36.0, cw - 8.0)
            cell_h = 0.0
            for child in tc:
                if child.tag == _TAG_P:
                    cell_h += estimate_paragraph_height_pt(child, style_index, geom, width_override_pt=cw)
                elif child.tag == _TAG_TBL:
                    cell_h += estimate_table_height_pt(child, style_index, geom)
            max_cell_h = max(max_cell_h, cell_h + 6.0)
        total_h += max(explicit_h, max_cell_h)
    return max(16.0, total_h)


def estimate_sdt_height_pt(
    sdt_element: Any,
    style_index: DocxPaginationStyleIndex,
    geom: SectionGeometry,
) -> float:
    """估算目录等块级内容控件的垂直高度。"""
    total = 0.0
    for p in sdt_element.iter(_TAG_P):
        total += estimate_paragraph_height_pt(p, style_index, geom)
    return max(16.0, total)


def is_sect_pr_continuous(sect_pr: Any) -> bool:
    """判断 w:sectPr 的分节类型是否为 continuous（不强制换页）。"""
    if sect_pr is None:
        return False
    t = sect_pr.find(_TAG_TYPE)
    if t is None:
        return False
    return (t.get(_ATTR_VAL) or "").strip() == "continuous"


@dataclass
class _TrackedPageSlot:
    """记录第一层解析产出的单个硬分页段（页面）及其块级高度，用于第二层按需重分配。"""

    blocks: list[dict[str, Any]]
    block_heights: list[float]
    geometry: SectionGeometry
    section_starts: list[int]  # 绑定到此槽位的 section 序号（用于更新页眉页脚目标页）


def _allocate_pages_to_segments(
    seg_heights: list[float],
    seg_capacities: list[float],
    target_total_pages: int,
) -> list[int]:
    """在至少每段占 1 页的前提下，按超出容量比例将剩余页数分配到各硬分页段。"""
    n = len(seg_heights)
    if n == 0:
        return []
    if target_total_pages <= n:
        return [1] * n

    rem = target_total_pages - n
    overflows = [max(0.0, h / max(120.0, cap) - 1.0) for h, cap in zip(seg_heights, seg_capacities)]
    total_overflow = sum(overflows)
    if total_overflow <= 0.0:
        weights = [max(1.0, h / max(120.0, cap)) for h, cap in zip(seg_heights, seg_capacities)]
        total_w = sum(weights)
    else:
        weights = overflows
        total_w = total_overflow

    raw = [rem * (w / total_w) for w in weights]
    extras = [int(x) for x in raw]
    leftover = rem - sum(extras)
    if leftover > 0:
        order = sorted(range(n), key=lambda i: raw[i] - extras[i], reverse=True)
        for idx in order[:leftover]:
            extras[idx] += 1
    return [1 + extras[i] for i in range(n)]


def calibrate_pages_tier2(
    slots: list[_TrackedPageSlot],
    *,
    meta_pages: Optional[int],
    has_soft_page_breaks: bool,
) -> tuple[list[list[dict[str, Any]]], dict[int, int]]:
    """第二层兜底分页：仅在无软分页缓存且页数不足时，在不改变任何块内容的前提下重新分配页码。

    返回 (新 pages 列表, section_ordinal -> 新起始页码映射)。
    """
    if not slots:
        return [[]], {}

    def _identity() -> tuple[list[list[dict[str, Any]]], dict[int, int]]:
        sec_map: dict[int, int] = {}
        pages: list[list[dict[str, Any]]] = []
        for idx, slot in enumerate(slots):
            pages.append(slot.blocks)
            for sec_ord in slot.section_starts:
                sec_map[sec_ord] = idx
        return pages, sec_map

    # 第一层已检测到 Word 软分页缓存时，尊重精确缓存，不做几何重排
    if has_soft_page_breaks:
        return _identity()

    seg_heights = [sum(slot.block_heights) for slot in slots]
    seg_caps = [slot.geometry.page_capacity_pt for slot in slots]
    raw_est_pages = sum(max(1, math.ceil(h / cap)) if h > 0 else 1 for h, cap in zip(seg_heights, seg_caps))

    target_pages: Optional[int] = None
    if meta_pages is not None and meta_pages > len(slots):
        # 防止 WPS 后台未分页完就保存导致的严重偏小元数据（如 9800 段文档 app.Pages=25）
        if raw_est_pages > max(meta_pages * 4, meta_pages + 30):
            target_pages = raw_est_pages
        else:
            target_pages = meta_pages
    elif meta_pages is None and raw_est_pages > len(slots) and raw_est_pages >= 2:
        # 元数据缺失（如 Apache POI 生成）但估算高度明显超过 1.35 页时才切分，避免影响短文档单测
        if any(h > cap * 1.35 for h, cap in zip(seg_heights, seg_caps)):
            target_pages = raw_est_pages

    if target_pages is None or target_pages <= len(slots):
        return _identity()

    allocations = _allocate_pages_to_segments(seg_heights, seg_caps, target_pages)

    new_pages: list[list[dict[str, Any]]] = []
    sec_map: dict[int, int] = {}

    for slot, n_pages, total_h in zip(slots, allocations, seg_heights):
        start_page_idx = len(new_pages)
        for sec_ord in slot.section_starts:
            sec_map[sec_ord] = start_page_idx

        if n_pages <= 1 or not slot.blocks or total_h <= 0.0:
            new_pages.append(slot.blocks)
            for _ in range(max(0, n_pages - 1)):
                new_pages.append([])
            continue

        buckets: list[list[dict[str, Any]]] = [[] for _ in range(n_pages)]
        acc = 0.0
        for block, bh in zip(slot.blocks, slot.block_heights):
            # 以块顶部位置落页；超大跨页表格保持完整留在起始页，后续块因 acc 累加自动跳到真实页码
            p_offset = min(n_pages - 1, int((acc / total_h) * n_pages))
            buckets[p_offset].append(block)
            acc += bh
        new_pages.extend(buckets)

    return new_pages, sec_map
