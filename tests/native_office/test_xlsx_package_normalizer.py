# Adapted from DocVortex fbc7461 (MIT).
"""回归 #54：修复 XLSX 视觉属性时保留同一绘图内的图表、图片和表格数据。"""

import base64
from io import BytesIO
import xml.etree.ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

from openpyxl import Workbook, load_workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.drawing.image import Image as XlsxImage
from openpyxl.worksheet.table import Table
from PIL import Image
import pytest

from rapid_doc._vendor.docvortex_core.analyzers.native.office.xlsx.package_normalizer import normalize_xlsx_package
from rapid_doc._vendor.docvortex_core.analyzers.native.office.xlsx.xlsx_converter import XlsxConverter

NS = {
    "s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "c": "http://schemas.openxmlformats.org/drawingml/2006/chart",
    "xdr": "http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing",
}
DRAWING = "xl/drawings/drawing1.xml"
CHART = "xl/charts/chart1.xml"
STYLES = "xl/styles.xml"


def _pack(members: dict[str, bytes]) -> bytes:
    """将内存中的 XML 和媒体成员打包。"""
    stream = BytesIO()
    with ZipFile(stream, "w", ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return stream.getvalue()


def _unpack(data: bytes) -> dict[str, bytes]:
    """读取所有成员，便于比较修复前后的字节。"""
    with ZipFile(BytesIO(data)) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


@pytest.fixture
def workbook_parts() -> dict[str, bytes]:
    """生成含表格、原始 PNG 和引用工作表数据的柱状图的工作簿。"""
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["Item", "Quantity"])
    sheet.append(["Apples", 37])
    sheet.append(["Pears", 23])
    sheet.add_table(Table(displayName="Sales", ref="A1:B3"))
    chart = BarChart()
    chart.add_data(Reference(sheet, min_col=2, min_row=1, max_row=3), titles_from_data=True)
    sheet.add_chart(chart, "G10")
    png = BytesIO()
    Image.new("RGB", (13, 7), "green").save(png, "PNG")
    sheet.add_image(XlsxImage(png), "D7")
    stream = BytesIO()
    workbook.save(stream)
    return _unpack(stream.getvalue())


def _geometry(angles: list[str]) -> str:
    """生成 openpyxl 会实际读取的自定义几何形状和连接点。"""
    sites = "".join(f'<a:cxn ang="{angle}"><a:pos x="0" y="0"/></a:cxn>' for angle in angles)
    return f"<a:custGeom><a:cxnLst>{sites}</a:cxnLst><a:pathLst/></a:custGeom>"


def _add_shape(parts: dict[str, bytes], props: str, text_body: str = "") -> None:
    """在图片和图表所在的绘图部件中添加独立形状锚点。"""
    drawing = ET.fromstring(parts[DRAWING])
    drawing.append(
        ET.fromstring(f"""
        <xdr:absoluteAnchor xmlns:xdr="{NS["xdr"]}" xmlns:a="{NS["a"]}">
          <xdr:pos x="0" y="0"/><xdr:ext cx="12700" cy="12700"/>
          <xdr:sp><xdr:nvSpPr><xdr:cNvPr id="3" name="Shape"/><xdr:cNvSpPr/></xdr:nvSpPr>
            <xdr:spPr>{props}</xdr:spPr>{text_body}</xdr:sp><xdr:clientData/>
        </xdr:absoluteAnchor>
    """)
    )
    parts[DRAWING] = ET.tostring(drawing)


def _check_conversion(data: bytes) -> None:
    """验证转换器重试后仍输出对应图片、表格数据和基于单元格的图表内容。"""
    converter = XlsxConverter()
    converter.convert(BytesIO(data))
    (page,) = converter.pages
    assert sorted(block["type"] for block in page) == ["chart", "image", "table"]
    blocks = {block["type"]: block for block in page}
    assert "Apples" in blocks["table"]["content"]
    assert "37" in blocks["chart"]["content"] and "23" in blocks["chart"]["content"]
    payload = base64.b64decode(blocks["image"]["image_base64"].split(",", 1)[1])
    with Image.open(BytesIO(payload)) as image:
        assert image.size == (13, 7)
        assert image.convert("RGB").getpixel((6, 3)) == pytest.approx((0, 128, 0), abs=2)


def test_connection_angles_preserve_picture_chart_and_table(workbook_parts):
    """复现原始角度越界异常，检查重试后的图片、图表和表格均可读取。"""
    _add_shape(workbook_parts, _geometry(["17694720", "-90", "cd2"]))
    data = _pack(workbook_parts)
    with pytest.raises(ValueError) as exc:
        load_workbook(BytesIO(data))
    assert "Max value is 360" in str(exc.value.__cause__)

    normalized = normalize_xlsx_package(data)
    parts = _unpack(normalized)
    assert {name for name in parts if parts[name] != workbook_parts[name]} == {DRAWING}
    sites = ET.fromstring(parts[DRAWING]).findall(".//a:cxn", NS)
    assert [site.get("ang") for site in sites] == ["0", "0", "0"]
    sheet = load_workbook(BytesIO(normalized)).active
    assert sheet.tables["Sales"].ref == "A1:B3"
    assert len(sheet._images) == len(sheet._charts) == 1
    _check_conversion(data)


def test_named_angle_alone_preserves_chart_and_image_after_normalization(workbook_parts):
    """单独的命名角度会让 openpyxl 跳过整个绘图，规范化后可读回图表和图片。"""
    _add_shape(workbook_parts, _geometry(["cd2"]))
    data = _pack(workbook_parts)
    with pytest.warns(UserWarning, match="DrawingML support is incomplete"):
        raw_sheet = load_workbook(BytesIO(data)).active
    assert not raw_sheet._charts and not raw_sheet._images

    normalized = normalize_xlsx_package(data)
    sites = ET.fromstring(_unpack(normalized)[DRAWING]).findall(".//a:cxn", NS)
    assert [site.get("ang") for site in sites] == ["0"]
    sheet = load_workbook(BytesIO(normalized)).active
    assert len(sheet._charts) == len(sheet._images) == 1


@pytest.mark.parametrize("encoding", ["GBK", "windows-936"])
def test_non_utf8_chart_survives_empty_fill_retry(workbook_parts, encoding):
    """修复空填充触发重试时，保留 ElementTree 不支持编码的图表原始字节及所有转换结果。"""
    raw_chart = workbook_parts[CHART]
    workbook_parts[CHART] = f'<?xml version="1.0" encoding="{encoding}"?>'.encode("ascii") + raw_chart.split(b"?>", 1)[-1]
    styles = ET.fromstring(workbook_parts[STYLES])
    styles.find("s:fills/s:fill", NS).clear()
    workbook_parts[STYLES] = ET.tostring(styles)
    data = _pack(workbook_parts)
    with pytest.raises(TypeError, match="Fill"):
        load_workbook(BytesIO(data))

    parts = _unpack(normalize_xlsx_package(data))
    assert parts[CHART] == workbook_parts[CHART]
    assert ET.fromstring(parts[STYLES]).find("s:fills/s:fill/s:patternFill", NS) is not None
    _check_conversion(data)


def test_drawing_percentages_fonts_lines_and_gradient(workbook_parts):
    """检查颜色的两种百分比单位和可选属性降级后，绘图仍可加载。"""
    _add_shape(
        workbook_parts,
        """
        <a:gradFill><a:gsLst>
          <a:gs pos="50%"><a:hslClr hue="0" sat="100000" lum="50%"/></a:gs>
          <a:gs pos="100000"><a:scrgbClr r="50000" g="-10" b="120%"/></a:gs>
        </a:gsLst></a:gradFill><a:ln w="-5"/>
    """,
        """
        <xdr:txBody><a:bodyPr/><a:p><a:r><a:rPr sz="0"><a:latin typeface="Test" pitchFamily="82"/></a:rPr>
        <a:t>Label</a:t></a:r></a:p></xdr:txBody>
    """,
    )
    normalized = normalize_xlsx_package(_pack(workbook_parts))
    drawing = ET.fromstring(_unpack(normalized)[DRAWING])
    assert drawing.find(".//a:hslClr", NS).attrib == {"hue": "0", "sat": "100", "lum": "50"}
    assert drawing.find(".//a:scrgbClr", NS).attrib == {"r": "50", "g": "0", "b": "100"}
    assert drawing.find(".//a:latin", NS).attrib == {"typeface": "Test"}
    assert drawing.find(".//a:rPr", NS).attrib == {}
    assert drawing.find(".//xdr:sp/xdr:spPr/a:ln", NS).attrib == {}
    assert [gs.get("pos") for gs in drawing.findall(".//a:gs", NS)] == [None, "100000"]
    sheet = load_workbook(BytesIO(normalized)).active
    assert len(sheet._images) == len(sheet._charts) == 1


def test_chart_layout_and_embedded_geometry_preserve_data(workbook_parts):
    """同时修复图表和内嵌形状，保留图表的数据引用。"""
    chart = ET.fromstring(workbook_parts[CHART])
    chart.insert(0, ET.fromstring(f'<style xmlns="{NS["c"]}" val="102"/>'))
    plot = chart.find(".//c:plotArea", NS)
    plot.insert(
        0,
        ET.fromstring(f"""
        <layout xmlns="{NS["c"]}"><manualLayout><x val="-1.2"/><w val="1.1"/></manualLayout></layout>
    """),
    )
    plot.find("c:barChart/c:gapWidth", NS).set("val", "150%")
    chart.append(ET.fromstring(f'<c:spPr xmlns:c="{NS["c"]}" xmlns:a="{NS["a"]}">{_geometry(["5400000"])}</c:spPr>'))
    refs = [node.text for node in chart.findall(".//c:f", NS)]
    workbook_parts[CHART] = ET.tostring(chart)
    data = _pack(workbook_parts)
    with pytest.raises(ValueError):
        load_workbook(BytesIO(data))

    normalized = ET.fromstring(_unpack(normalize_xlsx_package(data))[CHART])
    assert normalized.find("c:style", NS) is None
    assert list(normalized.find(".//c:manualLayout", NS)) == []
    assert normalized.find(".//c:gapWidth", NS) is None
    assert normalized.find(".//a:cxn", NS).get("ang") == "0"
    assert [node.text for node in normalized.findall(".//c:f", NS)] == refs
    _check_conversion(data)


def test_styles_preserve_font_fill_and_alignment(workbook_parts):
    """验证字体、图案和渐变填充、缩进在真实工作簿中均按规则恢复。"""
    styles = ET.fromstring(workbook_parts[STYLES])
    font = styles.find("s:fonts/s:font", NS)
    font.find("s:family", NS).set("val", "52")
    ET.SubElement(font, f"{{{NS['s']}}}u", val="")
    font.find("s:color", NS).set("tint", "NaN")
    pattern = styles.find("s:fills/s:fill/s:patternFill", NS)
    ET.SubElement(pattern, f"{{{NS['s']}}}fgColor", rgb="FFFFFFFF", tint="1.2")
    ET.SubElement(pattern, f"{{{NS['s']}}}bgColor", rgb="FF000000", tint="-2")
    fills = styles.find("s:fills", NS)
    fills.append(
        ET.fromstring(f"""
        <fill xmlns="{NS["s"]}"><gradientFill><stop position="1.5"><color rgb="FF000000"/></stop></gradientFill></fill>
    """)
    )
    fills.set("count", str(len(fills)))
    xf = styles.find("s:cellXfs/s:xf", NS)
    ET.SubElement(xf, f"{{{NS['s']}}}alignment", indent="-5", relativeIndent="300")
    dxfs = ET.SubElement(styles, f"{{{NS['s']}}}dxfs", count="1")
    dxf_font = ET.SubElement(ET.SubElement(dxfs, f"{{{NS['s']}}}dxf"), f"{{{NS['s']}}}font")
    ET.SubElement(dxf_font, f"{{{NS['s']}}}family", val="52")
    ET.SubElement(dxf_font, f"{{{NS['s']}}}u", val="")
    workbook_parts[STYLES] = ET.tostring(styles)
    data = _pack(workbook_parts)
    with pytest.raises(ValueError):
        load_workbook(BytesIO(data))

    normalized = normalize_xlsx_package(data)
    workbook = load_workbook(BytesIO(normalized))
    cell = workbook.active["A1"]
    assert cell.font.family is None and cell.font.u == "single" and cell.font.color.tint == 0
    assert cell.fill.fgColor.tint == 1 and cell.fill.bgColor.tint == -1
    assert cell.alignment.indent == 0 and cell.alignment.relativeIndent == 255
    assert workbook._fills[-1].stop[0].position == 1
    assert workbook._differential_styles[0].font.family is None and workbook._differential_styles[0].font.u == "single"
    _check_conversion(data)


@pytest.mark.parametrize(
    ("parent", "tag", "low", "high"),
    [
        ("chartSpace", "style", 1, 48),
        ("manualLayout", "x", -1, 1),
        ("manualLayout", "y", -1, 1),
        ("manualLayout", "w", 0, 1),
        ("manualLayout", "h", 0, 1),
        ("view3D", "rotX", -90, 90),
        ("view3D", "hPercent", 5, 500),
        ("catAx", "lblOffset", 0, 1000),
        ("bubbleChart", "bubbleScale", 0, 300),
        ("marker", "size", 2, 72),
        ("pieChart", "firstSliceAng", 0, 360),
        ("doughnutChart", "firstSliceAng", 0, 360),
        ("doughnutChart", "holeSize", 1, 90),
        ("ofPieChart", "secondPieSize", 5, 200),
        ("ofPieChart", "gapWidth", 0, 500),
        ("barChart", "gapWidth", 0, 500),
        ("bar3DChart", "gapWidth", 0, 500),
        ("barChart", "overlap", -100, 100),
    ],
)
def test_chart_bounds_only_apply_to_direct_qualified_children(parent, tag, low, high):
    """逐项检查闭区间、缺失及非有限值，仅删除对应父节点的同命名空间子项。"""
    chart = ET.Element(f"{{{NS['c']}}}{parent}")
    child_tag = f"{{{NS['c']}}}{tag}"
    for value in [low - 1, low, high, high + 1, "nan", "Inf", "10%", None]:
        child = ET.SubElement(chart, child_tag)
        if value is not None:
            child.set("val", str(value))
    ET.SubElement(chart, tag, val="invalid")
    ET.SubElement(ET.SubElement(chart, f"{{{NS['c']}}}ext"), child_tag)
    source = _pack({CHART: ET.tostring(chart)})
    result = ET.fromstring(_unpack(normalize_xlsx_package(source))[CHART])
    assert [node.get("val") for node in result.findall(child_tag)] == [str(low), str(high)]
    assert result.find(tag).get("val") == "invalid"
    assert result.find(f"c:ext/c:{tag}", NS) is not None


def test_valid_xml_and_relationships_are_byte_identical(workbook_parts):
    """合法数值、未匹配标签、文本、关系部件均不得触发 ZIP 重写。"""
    _add_shape(
        workbook_parts,
        '<a:xfrm rot="5400000"/>' + _geometry(["90"]),
        '<xdr:txBody><a:bodyPr/><a:p><a:r><a:t>ang="600"</a:t></a:r></a:p></xdr:txBody>',
    )
    chart = ET.fromstring(workbook_parts[CHART])
    chart.insert(0, ET.fromstring(f'<style xmlns="{NS["c"]}" val="10"/>'))
    workbook_parts[CHART] = ET.tostring(chart)
    assert ET.fromstring(workbook_parts[STYLES]).find("s:fonts/s:font/s:family", NS).get("val") == "2"
    invalid_drawing = f'<cxn xmlns="{NS["a"]}" ang="500"/>'.encode()
    workbook_parts["xl/drawings/_rels/test.xml"] = invalid_drawing
    workbook_parts["xl/charts/_rels/test.xml"] = f'<chartSpace xmlns="{NS["c"]}"><style val="102"/></chartSpace>'.encode()
    source = _pack(workbook_parts)
    assert normalize_xlsx_package(source) is source

    workbook_parts[DRAWING] = invalid_drawing
    normalized = normalize_xlsx_package(_pack(workbook_parts))
    assert normalize_xlsx_package(normalized) is normalized
    assert {name for name, data in _unpack(normalized).items() if data != workbook_parts[name]} == {DRAWING}


def test_drawing_required_defaults_and_optional_bounds():
    """区分缺失、非有限和百分号值，保留合法数值的原始拼写。"""
    drawing = ET.fromstring(f"""
        <drawing xmlns:a="{NS["a"]}">
          <a:cxn/><a:cxn ang=" "/><a:cxn ang="NaN"/><a:cxn ang="Inf"/><a:cxn ang=" 360.0 "/>
          <a:hslClr hue="0" lum="oops%"/><a:scrgbClr r="0.001%" g=" 1e2 " b=" 20000.5 "/>
          <a:ea pitchFamily="NaN"/><a:cs pitchFamily="52"/><a:sym pitchFamily="-1"/>
          <a:defRPr sz="400001"/><a:endParaRPr sz="100"/><a:ln w="Inf"/><a:gs/>
        </drawing>
    """)
    result = ET.fromstring(_unpack(normalize_xlsx_package(_pack({DRAWING: ET.tostring(drawing)})))[DRAWING])
    assert [elem.get("ang") for elem in result.findall("a:cxn", NS)] == ["0", "0", "0", "0", " 360.0 "]
    assert result.find("a:hslClr", NS).attrib == {"hue": "0", "sat": "0", "lum": "0"}
    assert result.find("a:scrgbClr", NS).attrib == {"r": "0.001", "g": " 1e2 ", "b": "20.0005"}
    for tag in ("ea", "sym", "defRPr", "ln", "gs"):
        assert result.find(f"a:{tag}", NS).attrib == {}
    assert result.find("a:cs", NS).get("pitchFamily") == "52"
    assert result.find("a:endParaRPr", NS).get("sz") == "100"


@pytest.mark.parametrize("position", [None, "NaN", "-Inf", "", "-0.2"])
def test_style_defaults_and_scope(position):
    """渐变位置必填，缩进非数值时可省略，工作表颜色和其他同名元素保持原样。"""
    styles = ET.fromstring(f"""
        <styleSheet xmlns="{NS["s"]}">
          <fonts><font><family/></font></fonts>
          <alignment indent="inf" relativeIndent="-2.50"/><gradientFill><stop/></gradientFill>
          <ext><tabColor tint="5"/><family val="42"/><stop position="2"/></ext>
        </styleSheet>
    """)
    if position is not None:
        styles.find("s:gradientFill/s:stop", NS).set("position", position)
    result = ET.fromstring(_unpack(normalize_xlsx_package(_pack({STYLES: ET.tostring(styles)})))[STYLES])
    assert result.find("s:fonts/s:font/s:family", NS) is None
    assert result.find("s:alignment", NS).attrib == {"relativeIndent": "-2.50"}
    assert result.find("s:gradientFill/s:stop", NS).get("position") == "0"
    assert result.find("s:ext/s:tabColor", NS).get("tint") == "5"
    assert result.find("s:ext/s:family", NS).get("val") == "42"
    assert result.find("s:ext/s:stop", NS).get("position") == "2"


def test_gradient_clamping_preserves_existing_endpoints(workbook_parts):
    """修复位置重合时保留原端点颜色，没有原端点时保留首个修复色标。"""
    styles = ET.fromstring(workbook_parts[STYLES])
    fills = styles.find("s:fills", NS)
    fills.append(
        ET.fromstring(f"""
        <fill xmlns="{NS["s"]}"><gradientFill>
          <stop position="1.5"><color rgb="FF111111"/></stop>
          <stop position="1"><color rgb="FF222222"/></stop>
          <stop><color rgb="FF333333"/></stop>
          <stop position="-0.5"><color rgb="FF444444"/></stop>
        </gradientFill></fill>
    """)
    )
    fills.set("count", str(len(fills)))
    workbook_parts[STYLES] = ET.tostring(styles)
    normalized = normalize_xlsx_package(_pack(workbook_parts))
    stops = load_workbook(BytesIO(normalized))._fills[-1].stop
    assert [(stop.position, stop.color.rgb) for stop in stops] == [(1, "FF222222"), (0, "FF333333")]
    assert normalize_xlsx_package(normalized) is normalized


def test_gradient_many_collisions_preserve_interleaved_children():
    """大量色标修复到同一端点时，保留原端点和穿插的扩展节点顺序。"""
    styles = ET.Element(f"{{{NS['s']}}}styleSheet")
    gradient = ET.SubElement(styles, f"{{{NS['s']}}}gradientFill")
    for index in range(4096):
        ET.SubElement(gradient, "extension", id=str(index))
        ET.SubElement(gradient, f"{{{NS['s']}}}stop", position="2")
    ET.SubElement(gradient, f"{{{NS['s']}}}stop", position="1")

    normalized = normalize_xlsx_package(_pack({STYLES: ET.tostring(styles)}))
    children = list(ET.fromstring(_unpack(normalized)[STYLES]).find("s:gradientFill", NS))
    assert [(node.tag, node.attrib) for node in children[:-1]] == [
        ("extension", {"id": str(index)}) for index in range(4096)
    ]
    assert (children[-1].tag, children[-1].attrib) == (f"{{{NS['s']}}}stop", {"position": "1"})
