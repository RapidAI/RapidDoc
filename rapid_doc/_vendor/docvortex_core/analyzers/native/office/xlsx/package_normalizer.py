# Adapted from DocVortex fbc7461 (MIT).
from io import BytesIO
import math
import re
import xml.etree.ElementTree as ET
from zipfile import BadZipFile, ZipInfo

from .....foundation.ooxml_zip import OoxmlZipFile
from ..opc import write_zip_package

SPREADSHEETML_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
DRAWINGML_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
CHARTML_NS = "http://schemas.openxmlformats.org/drawingml/2006/chart"
_S = f"{{{SPREADSHEETML_NS}}}"
_A = f"{{{DRAWINGML_NS}}}"
_C = f"{{{CHARTML_NS}}}"
_STYLE_COLOR_TAGS = {_S + tag for tag in ("color", "fgColor", "bgColor")}
_PERCENT_ATTRS = {_A + "hslClr": ("sat", "lum"), _A + "scrgbClr": ("r", "g", "b")}
_OPTIONAL_DRAWING_ATTRS = {
    **dict.fromkeys((_A + tag for tag in ("latin", "ea", "cs", "sym")), ("pitchFamily", 0, 52)),
    **dict.fromkeys((_A + tag for tag in ("rPr", "defRPr", "endParaRPr")), ("sz", 100, 400000)),
    _A + "ln": ("w", 0, 20116800),
    _A + "gs": ("pos", 0, 100000),
}
_CHART_CHILD_BOUNDS = {
    _C + "chartSpace": {_C + "style": (1, 48)},
    _C + "manualLayout": {_C + "x": (-1, 1), _C + "y": (-1, 1), _C + "w": (0, 1), _C + "h": (0, 1)},
    _C + "view3D": {_C + "rotX": (-90, 90), _C + "hPercent": (5, 500)},
    _C + "catAx": {_C + "lblOffset": (0, 1000)},
    _C + "bubbleChart": {_C + "bubbleScale": (0, 300)},
    _C + "marker": {_C + "size": (2, 72)},
    _C + "pieChart": {_C + "firstSliceAng": (0, 360)},
    _C + "doughnutChart": {_C + "firstSliceAng": (0, 360), _C + "holeSize": (1, 90)},
    _C + "ofPieChart": {_C + "secondPieSize": (5, 200), _C + "gapWidth": (0, 500)},
    _C + "barChart": {_C + "gapWidth": (0, 500), _C + "overlap": (-100, 100)},
    _C + "bar3DChart": {_C + "gapWidth": (0, 500)},
}
SHARED_STRINGS_PATH = "xl/sharedStrings.xml"
STYLES_PATH = "xl/styles.xml"
WORKSHEET_PREFIX = "xl/worksheets/"
WORKSHEET_SUFFIX = ".xml"
UNDERLINE_TAG = f"{{{SPREADSHEETML_NS}}}u"
FILLS_TAG = f"{{{SPREADSHEETML_NS}}}fills"
FILL_TAG = f"{{{SPREADSHEETML_NS}}}fill"
PATTERN_FILL_TAG = f"{{{SPREADSHEETML_NS}}}patternFill"
AUTOFILTER_TAG = f"{{{SPREADSHEETML_NS}}}autoFilter"
DIMENSION_TAG = f"{{{SPREADSHEETML_NS}}}dimension"
SHEET_DATA_TAG = f"{{{SPREADSHEETML_NS}}}sheetData"
CELL_TAG = f"{{{SPREADSHEETML_NS}}}c"
UNDERLINE_VAL_ATTRS = ("val", f"{{{SPREADSHEETML_NS}}}val")
VALID_UNDERLINE_VALUES = {
    "single",
    "double",
    "singleAccounting",
    "doubleAccounting",
    "none",
}
ROW_ONLY_RANGE_RE = re.compile(r"^\$?([1-9][0-9]*):\$?([1-9][0-9]*)$")
CELL_REF_RE = re.compile(r"^\$?([A-Za-z]{1,3})\$?[1-9][0-9]*$")
CELL_RANGE_RE = re.compile(r"^\$?([A-Za-z]{1,3})\$?[1-9][0-9]*:\$?([A-Za-z]{1,3})\$?[1-9][0-9]*$")
WHOLE_COLUMN_RANGE_RE = re.compile(r"^\$?([A-Za-z]{1,3}):\$?([A-Za-z]{1,3})$")
MAX_EXCEL_COLUMN = "XFD"


def normalize_xlsx_package(file_bytes: bytes) -> bytes:
    """在进入 openpyxl 前修复常见 XLSX 包级兼容问题。"""
    try:
        with OoxmlZipFile(BytesIO(file_bytes)) as source:
            rewritten_members: list[tuple[ZipInfo, bytes]] = []
            changed = False

            for info in source.infolist():
                member_data = source.read(info.filename)
                normalized_data = _normalize_xlsx_member(info.filename, member_data)
                if normalized_data != member_data:
                    changed = True
                member_data = normalized_data
                rewritten_members.append((info, member_data))
    except BadZipFile as exc:
        raise ValueError("Invalid XLSX package: file is not a ZIP archive.") from exc

    if not changed:
        return file_bytes

    return write_zip_package(rewritten_members)


def strip_xlsx_ole_objects_for_openpyxl(file_bytes: bytes) -> bytes:
    """仅为 openpyxl 读取副本移除会被误判为列定义的 oleObjects。"""

    try:
        with OoxmlZipFile(BytesIO(file_bytes)) as source:
            rewritten_members: list[tuple[ZipInfo, bytes]] = []
            changed = False
            for info in source.infolist():
                member_data = source.read(info.filename)
                if _is_worksheet_xml(info.filename):
                    normalized_data = _remove_worksheet_ole_objects(member_data)
                    changed = changed or normalized_data != member_data
                    member_data = normalized_data
                rewritten_members.append((info, member_data))
    except BadZipFile as exc:
        raise ValueError("Invalid XLSX package: file is not a ZIP archive.") from exc
    return write_zip_package(rewritten_members) if changed else file_bytes


def _parse_xml_root(xml_bytes: bytes) -> ET.Element | None:
    """解析 XML 字节，遇到格式错误或 ElementTree 不支持的编码时跳过该部件。"""
    try:
        return ET.fromstring(xml_bytes)
    except (ET.ParseError, ValueError, LookupError):
        return None


def _remove_worksheet_ole_objects(xml_bytes: bytes) -> bytes:
    """删除 worksheet 的 oleObjects 容器，原始 ZIP 仍由公式解析器持有。"""

    root = _parse_xml_root(xml_bytes)
    if root is None:
        return xml_bytes
    changed = False
    for child in list(root):
        if child.tag.rsplit("}", 1)[-1] != "oleObjects":
            continue
        root.remove(child)
        changed = True
    if not changed:
        return xml_bytes
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _normalize_xlsx_member(member_name: str, member_data: bytes) -> bytes:
    """根据 XLSX 包内成员路径分发 XML 兼容性规范化逻辑。"""
    if member_name == SHARED_STRINGS_PATH:
        return _normalize_shared_strings_xml(member_data)
    if member_name == STYLES_PATH:
        return _normalize_styles_xml(member_data)
    if _is_worksheet_xml(member_name):
        return _normalize_worksheet_xml(member_data)
    if _is_drawing_xml(member_name):
        return _normalize_drawing_xml(member_data)
    if _is_chart_xml(member_name):
        return _normalize_chart_xml(member_data)
    return member_data


def _is_drawing_xml(member_name: str) -> bool:
    """仅选择绘图 XML，跳过关系文件。"""
    return member_name.startswith("xl/drawings/") and member_name.endswith(".xml") and "/_rels/" not in member_name


def _is_chart_xml(member_name: str) -> bool:
    """仅选择图表 XML，跳过关系文件。"""
    return member_name.startswith("xl/charts/") and member_name.endswith(".xml") and "/_rels/" not in member_name


def _parse_finite_float(raw: str | None) -> float | None:
    """解析有限浮点数，带百分号或无法转换的值交由调用方处理。"""
    if raw is None or not (text := raw.strip()):
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _format_decimal(value: float) -> str:
    """以普通十进制写回修复值，去掉多余的小数位和负零。"""
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def _in_bounds(value: float | None, low: float, high: float) -> bool:
    """判断解析值是否在闭区间内。"""
    return value is not None and low <= value <= high


def _normalize_drawing_percentage(elem: ET.Element, attr: str) -> bool:
    """保留合法百分数，换算百分号或千分之一百分比写法。"""
    raw = elem.get(attr, "").strip()
    value = _parse_finite_float(raw)
    if _in_bounds(value, 0, 100):
        return False
    if raw.endswith("%"):
        value = _parse_finite_float(raw[:-1])
    elif value is not None and value > 100:
        value /= 1000
    elem.set(attr, _format_decimal(max(0, min(value or 0, 100))))
    return True


def _normalize_drawing_elements(root: ET.Element) -> bool:
    """修复形状的必填数值，只移除超出 openpyxl 范围的可选属性。"""
    changed = False
    for elem in root.iter():
        if elem.tag == _A + "cxn":
            if not _in_bounds(_parse_finite_float(elem.get("ang")), 0, 360):
                elem.set("ang", "0")
                changed = True
        elif elem.tag in _PERCENT_ATTRS:
            for attr in _PERCENT_ATTRS[elem.tag]:
                changed |= _normalize_drawing_percentage(elem, attr)
        elif elem.tag in _OPTIONAL_DRAWING_ATTRS:
            attr, low, high = _OPTIONAL_DRAWING_ATTRS[elem.tag]
            if attr in elem.attrib and not _in_bounds(_parse_finite_float(elem.get(attr)), low, high):
                del elem.attrib[attr]
                changed = True
    return changed


def _normalize_drawing_xml(xml_bytes: bytes) -> bytes:
    """规范化绘图部件；无改动时保留原始字节。"""
    root = _parse_xml_root(xml_bytes)
    if root is None:
        return xml_bytes
    if not _normalize_drawing_elements(root):
        return xml_bytes
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _drop_invalid_children(parent: ET.Element, bounds: dict[str, tuple[int, int]]) -> bool:
    """仅移除当前父节点下 val 缺失或越界的指定子节点。"""
    changed = False
    for child in list(parent):
        if child.tag in bounds and not _in_bounds(_parse_finite_float(child.get("val")), *bounds[child.tag]):
            parent.remove(child)
            changed = True
    return changed


def _normalize_chart_xml(xml_bytes: bytes) -> bytes:
    """在同一 XML 树上修复图表的内嵌形状和可选布局参数。"""
    root = _parse_xml_root(xml_bytes)
    if root is None:
        return xml_bytes
    changed = _normalize_drawing_elements(root)
    for parent in root.iter():
        if parent.tag in _CHART_CHILD_BOUNDS:
            changed |= _drop_invalid_children(parent, _CHART_CHILD_BOUNDS[parent.tag])
    if not changed:
        return xml_bytes
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _normalize_shared_strings_xml(xml_bytes: bytes) -> bytes:
    """规范化共享字符串 XML 中 openpyxl 无法接受的富文本属性。"""
    root = _parse_xml_root(xml_bytes)
    if root is None:
        return xml_bytes

    changed = False
    for underline in root.findall(f".//{UNDERLINE_TAG}"):
        if _drop_blank_underline_value(underline):
            changed = True

    if not changed:
        return xml_bytes

    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _clamp_style_attr(elem: ET.Element, attr: str, low: int, high: int, *, required: bool = False) -> bool:
    """越界值钳制到端点，无效值按属性是否必填补零或删除。"""
    raw = elem.get(attr)
    value = _parse_finite_float(raw)
    if _in_bounds(value, low, high) or (raw is None and not required):
        return False
    if value is None and not required:
        del elem.attrib[attr]
    else:
        elem.set(attr, _format_decimal(max(low, min(value or 0, high))))
    return True


def _normalize_gradient_stops(gradient: ET.Element) -> bool:
    """钳制渐变位置，优先保留已占用端点的合法色标，避免修复产生重复位置。"""
    stop_tag = _S + "stop"
    occupied = {_parse_finite_float(stop.get("position")) for stop in gradient.iterfind(stop_tag)}
    kept = []
    changed = False
    for child in gradient:
        if child.tag == stop_tag and _clamp_style_attr(child, "position", 0, 1, required=True):
            changed = True
            position = float(child.attrib["position"])
            if position in occupied:
                continue
            occupied.add(position)
        kept.append(child)
    if changed:
        gradient[:] = kept
    return changed


def _normalize_styles_xml(xml_bytes: bytes) -> bytes:
    """规范化样式表中的字体、填充、颜色和对齐属性。"""
    root = _parse_xml_root(xml_bytes)
    if root is None:
        return xml_bytes

    changed = False
    fills = root.find(FILLS_TAG)
    if fills is not None:
        for fill in fills.findall(FILL_TAG):
            if _ensure_fill_has_pattern(fill):
                changed = True

    for font in (*root.findall(f"{_S}fonts/{_S}font"), *root.findall(f"{_S}dxfs/{_S}dxf/{_S}font")):
        changed |= _drop_invalid_children(font, {_S + "family": (0, 14)})
        for underline in font.iter(UNDERLINE_TAG):
            changed |= _drop_blank_underline_value(underline)
    for elem in root.iter():
        if elem.tag in _STYLE_COLOR_TAGS:
            changed |= _clamp_style_attr(elem, "tint", -1, 1)
        elif elem.tag == _S + "alignment":
            changed |= _clamp_style_attr(elem, "indent", 0, 255)
            changed |= _clamp_style_attr(elem, "relativeIndent", -255, 255)
        elif elem.tag == _S + "gradientFill":
            changed |= _normalize_gradient_stops(elem)

    if not changed:
        return xml_bytes

    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _normalize_worksheet_xml(xml_bytes: bytes) -> bytes:
    """规范化 worksheet XML 中会阻断 openpyxl 加载的行范围筛选器。"""
    root = _parse_xml_root(xml_bytes)
    if root is None:
        return xml_bytes

    changed = False
    for auto_filter in root.findall(f".//{AUTOFILTER_TAG}"):
        if _normalize_auto_filter_ref(root, auto_filter):
            changed = True

    if not changed:
        return xml_bytes

    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _drop_blank_underline_value(underline: ET.Element) -> bool:
    """删除空白 underline val，保留 <u/> 的默认单下划线语义。"""
    for attr_name in UNDERLINE_VAL_ATTRS:
        attr_value = underline.attrib.get(attr_name)
        if attr_value is None:
            continue
        if attr_value.strip() == "":
            del underline.attrib[attr_name]
            return True
        if attr_value not in VALID_UNDERLINE_VALUES:
            return False
    return False


def _ensure_fill_has_pattern(fill: ET.Element) -> bool:
    """为空 fill 补一个空 patternFill，保留原 fillId 顺序和样式引用。"""
    if len(fill):
        return False

    fill.append(ET.Element(PATTERN_FILL_TAG))
    return True


def _normalize_auto_filter_ref(root: ET.Element, auto_filter: ET.Element) -> bool:
    """将 autoFilter 的纯行范围 ref 扩展为 openpyxl 可接受的单元格范围。"""
    ref = auto_filter.attrib.get("ref")
    if not ref:
        return False

    rows = _parse_row_only_range(ref)
    if rows is None:
        return False

    min_col, max_col = _resolve_worksheet_column_bounds(root)
    auto_filter.set("ref", f"{min_col}{rows[0]}:{max_col}{rows[1]}")
    return True


def _parse_row_only_range(ref: str) -> tuple[int, int] | None:
    """解析 Excel 行范围写法，仅接受正整数且起止顺序有效的范围。"""
    match = ROW_ONLY_RANGE_RE.match(ref)
    if match is None:
        return None

    min_row, max_row = int(match.group(1)), int(match.group(2))
    if min_row > max_row:
        return None
    return min_row, max_row


def _resolve_worksheet_column_bounds(root: ET.Element) -> tuple[str, str]:
    """优先从 dimension 获取列边界，失败时退回扫描 sheetData。"""
    dimension = root.find(DIMENSION_TAG)
    if dimension is not None:
        columns = _column_bounds_from_ref(dimension.attrib.get("ref", ""))
        if columns is not None:
            return columns

    columns = _column_bounds_from_sheet_data(root)
    if columns is not None:
        return columns

    return "A", MAX_EXCEL_COLUMN


def _column_bounds_from_ref(ref: str) -> tuple[str, str] | None:
    """从 dimension/ref 这类范围字符串中解析起止列。"""
    ref = ref.strip()
    if not ref:
        return None

    range_match = CELL_RANGE_RE.match(ref)
    if range_match is not None:
        return (
            range_match.group(1).upper(),
            range_match.group(2).upper(),
        )

    cell_match = CELL_REF_RE.match(ref)
    if cell_match is not None:
        column = cell_match.group(1).upper()
        return column, column

    whole_column_match = WHOLE_COLUMN_RANGE_RE.match(ref)
    if whole_column_match is not None:
        return (
            whole_column_match.group(1).upper(),
            whole_column_match.group(2).upper(),
        )

    return None


def _column_bounds_from_sheet_data(root: ET.Element) -> tuple[str, str] | None:
    """扫描 sheetData 里的单元格引用，推导工作表真实列范围。"""
    sheet_data = root.find(SHEET_DATA_TAG)
    if sheet_data is None:
        return None

    column_indexes = []
    for cell in sheet_data.findall(f".//{CELL_TAG}"):
        column = _column_from_cell_ref(cell.attrib.get("r", ""))
        if column is not None:
            column_indexes.append(_column_to_index(column))

    if not column_indexes:
        return None

    return (
        _index_to_column(min(column_indexes)),
        _index_to_column(max(column_indexes)),
    )


def _column_from_cell_ref(cell_ref: str) -> str | None:
    """从 A1 形式的单元格引用中提取列名。"""
    match = CELL_REF_RE.match(cell_ref)
    if match is None:
        return None
    return match.group(1).upper()


def _column_to_index(column: str) -> int:
    """将 Excel 列名转换为 1-based 数字索引。"""
    index = 0
    for char in column.upper():
        if not "A" <= char <= "Z":
            return 0
        index = index * 26 + ord(char) - ord("A") + 1
    return index


def _index_to_column(index: int) -> str:
    """将 1-based 数字索引转换为 Excel 列名。"""
    column = []
    while index:
        index, remainder = divmod(index - 1, 26)
        column.append(chr(ord("A") + remainder))
    return "".join(reversed(column))


def _is_worksheet_xml(member_name: str) -> bool:
    """判断包内成员是否为普通 worksheet XML。"""
    return (
        member_name.startswith(WORKSHEET_PREFIX)
        and member_name.endswith(WORKSHEET_SUFFIX)
        and not member_name.startswith(f"{WORKSHEET_PREFIX}_rels/")
    )
