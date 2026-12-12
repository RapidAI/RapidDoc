from io import BytesIO

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from rapid_doc._vendor.docvortex_core.analyzers.native.office.docx.docx_converter import DocxConverter
from rapid_doc._vendor.docvortex_core.analyzers.native.office.docx.run_text import _extract_run_text
from rapid_doc._vendor.docvortex_core.analyzers.native.office.equation.omml import load_string


def test_symbol_text_respects_font_ranges():
    run = Document().add_paragraph().add_run("a\uf061中\t\uf0b7")
    run.font.name = "Arial"
    fonts = run._element.rPr.rFonts
    fonts.set(qn("w:hAnsi"), "Symbol")
    assert _extract_run_text(run) == "aα中\t•"
    fonts.set(qn("w:ascii"), "Symbol")
    assert _extract_run_text(run) == "αα中\t•"


def test_heading_depth_does_not_override_word_numbering():
    doc = Document()
    numbering = doc.part.numbering_part.element
    abstract = next(item for item in numbering.findall(qn("w:abstractNum"))
                    if item.find(".//" + qn("w:numFmt")).get(qn("w:val")) == "decimal")
    abstract_id = int(abstract.get(qn("w:abstractNumId")))
    first = numbering.add_num(abstract_id)
    first.add_lvlOverride(ilvl=0).add_startOverride(5)
    second = numbering.add_num(abstract_id)
    for index, instance in enumerate((first, second, first)):
        para = doc.add_heading(f"Heading {index}", level=3)
        props = para._p.get_or_add_pPr().get_or_add_numPr()
        props.get_or_add_numId().val = instance.numId
        props.get_or_add_ilvl().val = 0
    data = BytesIO()
    doc.save(data)
    data.seek(0)
    converter = DocxConverter()
    converter.convert(data)
    assert [b.get("section_number") for page in converter.pages for b in page] == ["5", "1", "6"]


def test_direct_outline_does_not_pollute_shared_style():
    doc = Document()
    first, body, last = [doc.add_paragraph(style="Heading 1") for _ in range(3)]
    level = OxmlElement("w:outlineLvl")
    level.set(qn("w:val"), "9")
    body._p.get_or_add_pPr().append(level)
    converter = DocxConverter()
    assert converter._get_label_and_level(first) == ("Heading", 1)
    assert converter._get_label_and_level(body) == ("Normal", None)
    assert converter._get_label_and_level(last) == ("Heading", 1)
    converter._reset_document_state()
    assert not converter._style_label_cache


def test_omml_missing_delimiter_properties_uses_default_parentheses():
    xml = """<root xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">
        <m:oMath><m:d><m:e><m:r><m:t>x</m:t></m:r></m:e></m:d></m:oMath>
    </root>"""
    explicit = xml.replace("<m:d>", '<m:d><m:dPr><m:begChr m:val="("/><m:endChr m:val=")"/></m:dPr>')
    result = str(next(load_string(xml)))
    assert "x" in result and "(" in result and ")" in result
    assert result == str(next(load_string(explicit)))
