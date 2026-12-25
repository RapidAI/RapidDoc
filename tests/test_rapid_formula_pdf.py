from pathlib import Path
from unittest.mock import MagicMock

import pypdfium2 as pdfium
import pytest

from rapid_doc.model.common.registry import model_directory
from rapid_doc.model.formula.rapid_formula_pdf import (
    RapidFormulaPdfModel,
    _extract_page_primitives_full,
    _has_unhandled_vector_path,
    check_page_born_digital,
    extract_page_primitives,
    tree_to_latex,
    use_pdf_formula_fastpath,
)
from rapid_doc.model.formula.rapid_formula_self.utils.typings import ModelType

ROOT = Path(__file__).resolve().parents[1]
DEMO2_PDF = ROOT / "demo" / "pdfs" / "demo2.pdf"
DEMO05_PDF = ROOT / "demo" / "pdfs" / "05.pdf"
MATHTYPE_PDF = ROOT / "demo" / "pdfs" / "示例1-论文模板.pdf"
LOCAL_MODEL = model_directory() / "rapid_formula_pdf.onnx"


def test_fastpath_config_switch():
    assert use_pdf_formula_fastpath(None)
    assert use_pdf_formula_fastpath({})
    assert use_pdf_formula_fastpath({"model_type": ModelType.RAPID_FORMULA_M})
    assert use_pdf_formula_fastpath({"pdf_fastpath": True})
    assert use_pdf_formula_fastpath({"model_type": ModelType.RAPID_FORMULA_PDF})
    assert use_pdf_formula_fastpath({"model_type": "rapid_formula_pdf"})
    assert not use_pdf_formula_fastpath({"pdf_fastpath": False})
    assert not use_pdf_formula_fastpath({"enable": False})
    assert not use_pdf_formula_fastpath({"pdf_fastpath": True, "custom_model": MagicMock()})


def test_tree_to_latex_postprocess_cleanup():
    # Single-row aligned with adjacent \text/\mathrm ASCII fragments collapses cleanly to \min / \mathrm{...}
    nodes = [
        {"char": "m", "bbox": [0, 0, 5, 8], "size": 8.0, "kind": "char", "font_cmd": "mathrm", "env": "aligned", "latex_sym": "m"},
        {"char": "i", "bbox": [5, 0, 8, 8], "size": 8.0, "kind": "text", "font_cmd": "", "env": "", "latex_sym": "<PASSTHROUGH>"},
        {"char": "n", "bbox": [8, 0, 13, 8], "size": 8.0, "kind": "char", "font_cmd": "mathrm", "env": "", "latex_sym": "n"},
        {"char": "x", "bbox": [16, 0, 21, 8], "size": 8.0, "kind": "char", "font_cmd": "", "env": "", "latex_sym": "x"},
    ]
    parents = [-1, 0, 1, 0]
    relations = ["root", "right", "right", "cellr"]
    latex, diag = tree_to_latex(nodes, parents, relations)
    assert diag["ok"] is True
    assert r"\begin{aligned}" not in latex
    assert latex == r"\min x"

    # Standalone root empty slot with single script unwraps cleanly (no spurious {}^{\tau})
    empty_nodes = [
        {"char": "", "bbox": [0, 0, 0, 0], "size": 10.0, "kind": "empty", "font_cmd": "", "env": "", "latex_sym": "<PASSTHROUGH>"},
        {"char": "\u03c4", "bbox": [0, 0, 5, 8], "size": 8.0, "kind": "char", "font_cmd": "", "env": "", "latex_sym": r"\tau"},
    ]
    latex2, diag2 = tree_to_latex(empty_nodes, [-1, 0], ["root", "sup"])
    assert diag2["ok"] is True
    assert latex2 == r"\tau"

    # Unescaped '%' in canonical symbols must be escaped to '\%' so MathJax/KaTeX doesn't comment out '}'
    pct_nodes = [
        {"char": "Q", "bbox": [0, 0, 8, 10], "size": 10.0, "kind": "char", "font_cmd": "", "env": "", "latex_sym": "Q"},
        {"char": "%", "bbox": [8, 4, 14, 11], "size": 7.0, "kind": "char", "font_cmd": "", "env": "", "latex_sym": "%"},
    ]
    latex3, diag3 = tree_to_latex(pct_nodes, [-1, 0], ["root", "sub"])
    assert diag3["ok"] is True
    assert latex3 == r"Q_{\%}"

    # Accent node with non-backslash latex_sym '^' must emit \hat{A}, not ^{A}
    hat_nodes = [
        {"char": "\u02c6", "bbox": [1, 0, 5, 2], "size": 10.0, "kind": "accent", "font_cmd": "", "env": "", "latex_sym": "^"},
        {"char": "A", "bbox": [0, 2, 7, 10], "size": 10.0, "kind": "char", "font_cmd": "", "env": "", "latex_sym": "A"},
    ]
    latex4, diag4 = tree_to_latex(hat_nodes, [-1, 0], ["root", "accentee"])
    assert diag4["ok"] is True
    assert latex4 == r"\hat{A}"

    # Invalid fence delimiter must not emit \left x; array must include column spec; substack uses \substack{...}
    fence_nodes = [
        {"char": "x", "bbox": [0, 0, 5, 8], "size": 8.0, "kind": "fence_l", "font_cmd": "", "env": "", "latex_sym": "x"},
    ]
    latex5, _ = tree_to_latex(fence_nodes, [-1], ["root"])
    assert r"\left" not in latex5 and latex5 == "x"

    arr_nodes = [
        {"char": "a", "bbox": [0, 0, 5, 8], "size": 8.0, "kind": "char", "font_cmd": "", "env": "array", "latex_sym": "a"},
        {"char": "b", "bbox": [10, 0, 15, 8], "size": 8.0, "kind": "char", "font_cmd": "", "env": "", "latex_sym": "b"},
        {"char": "c", "bbox": [0, 12, 5, 20], "size": 8.0, "kind": "char", "font_cmd": "", "env": "", "latex_sym": "c"},
    ]
    latex6, _ = tree_to_latex(arr_nodes, [-1, 0, 0], ["root", "cellr", "celld"])
    assert r"\begin{array}{cc}" in latex6 and r"\end{array}" in latex6

    sub_nodes = [
        {"char": "i", "bbox": [0, 0, 5, 8], "size": 8.0, "kind": "char", "font_cmd": "", "env": "substack", "latex_sym": "i"},
        {"char": "j", "bbox": [0, 10, 5, 18], "size": 8.0, "kind": "char", "font_cmd": "", "env": "", "latex_sym": "j"},
    ]
    latex7, _ = tree_to_latex(sub_nodes, [-1, 0], ["root", "celld"])
    assert latex7 == r"\substack{i \\ j}"

    # Exhaustive audit: every canonical symbol produces brace-balanced, comment-safe LaTeX
    from rapid_doc.model.formula.rapid_formula_pdf import CANONICAL_SYMBOLS
    for sym in CANONICAL_SYMBOLS:
        if sym == "<PASSTHROUGH>":
            continue
        nd = {"char": "", "bbox": [0, 0, 5, 8], "size": 8.0, "kind": "char", "font_cmd": "", "env": "", "latex_sym": sym}
        out, _ = tree_to_latex([nd], [-1], ["root"])
        stripped = out.replace(r"\{", "").replace(r"\}", "")
        assert stripped.count("{") == stripped.count("}"), f"Unbalanced braces for {sym}: {out}"
        assert not (out.startswith("%") or " %" in out), f"Unescaped % for {sym}: {out}"


@pytest.mark.skipif(not DEMO2_PDF.is_file() or not DEMO05_PDF.is_file(), reason="demo PDFs missing")
def test_dual_layer_ocr_gate():
    doc_digital = pdfium.PdfDocument(str(DEMO2_PDF))
    try:
        ok, reason = check_page_born_digital(doc_digital[0])
        assert ok is True, reason
        glyphs, _ = extract_page_primitives(doc_digital[0])
        assert len(glyphs) > 50
    finally:
        doc_digital.close()

    doc_scan = pdfium.PdfDocument(str(DEMO05_PDF))
    try:
        ok, reason = check_page_born_digital(doc_scan[0])
        assert ok is False
        assert reason in ("dual_layer_ocr_invisible_text", "full_page_image_scan")
    finally:
        doc_scan.close()


@pytest.mark.skipif(not LOCAL_MODEL.is_file() or not DEMO2_PDF.is_file(), reason="local model or demo2.pdf missing")
def test_rapid_formula_pdf_local_onnx_and_pipeline():
    from rapid_doc.backend.pipeline.pipeline_analyze import doc_analyze
    from rapid_doc.cli.common import convert_pdf_to_bytes_by_pypdfium2
    from rapid_doc.model.formula.rapid_formula_model import RapidFormulaModel

    # 1. Pure RapidFormula-PDF mode loads without initializing RapidFormula-M
    pure_model = RapidFormulaModel({
        "model_type": "rapid_formula_pdf",
        "model_dir_or_path": str(LOCAL_MODEL),
    })
    assert pure_model.pdf_engine is not None
    assert pure_model.latex_engine is None
    assert pure_model.pdf_engine.n_slots == 12
    assert len(pure_model.pdf_engine.vocab) > 50

    # 2. Default RapidDoc pipeline (no pdf_fastpath flag needed) uses RapidFormula-PDF on born-digital demo2.pdf
    demo2_slice, _ = convert_pdf_to_bytes_by_pypdfium2(DEMO2_PDF.read_bytes(), 0, 1)
    infer_results, _, _, _, _ = doc_analyze(
        [demo2_slice],
        lang_list=["en"],
        parse_method="auto",
        formula_enable=True,
        table_enable=False,
    )
    assert len(infer_results[0]) == 2
    formulas = [
        item for page in infer_results[0] for item in page["layout_dets"]
        if item.get("latex")
    ]
    assert len(formulas) >= 5
    assert all(isinstance(item["latex"], str) and item["latex"].strip() for item in formulas)

    # 3. End-to-end RapidDoc pipeline on dual-layer scanned 05.pdf (page 0) falls back cleanly
    scan_slice, _ = convert_pdf_to_bytes_by_pypdfium2(DEMO05_PDF.read_bytes(), 0, 0)
    infer_scan, _, _, _, _ = doc_analyze(
        [scan_slice],
        lang_list=["ch"],
        parse_method="auto",
        formula_enable=True,
        table_enable=False,
        formula_config={"pdf_fastpath": True, "pdf_model_dir_or_path": str(LOCAL_MODEL)},
    )
    assert len(infer_scan[0]) == 1


@pytest.mark.skipif(not LOCAL_MODEL.is_file() or not MATHTYPE_PDF.is_file(), reason="local model or MathType PDF missing")
def test_mathtype_matrix_fontsize_symbolmt_and_vector_radical():
    model = RapidFormulaPdfModel(model_dir_or_path=LOCAL_MODEL)
    doc = pdfium.PdfDocument(str(MATHTYPE_PDF))
    try:
        page = doc[5]  # Page 6: MathType section
        glyphs, rules = extract_page_primitives(page)
        # Verify matrix-scaled effective font size recovered (not raw Tf=1.0)
        assert any(g["size"] > 8.0 for g in glyphs)

        tex1, ok1, _ = model.predict_region(page, glyphs, rules, (260, 400, 325, 438))
        assert ok1 and r"\sum" in tex1 and r"\frac" in tex1 and r"\pi" in tex1

        tex2, ok2, _ = model.predict_region(page, glyphs, rules, (173, 448, 218, 465))
        assert ok2 and "E = m c^{2}" in tex2

        tex3, ok3, _ = model.predict_region(page, glyphs, rules, (250, 476, 333, 515))
        assert ok3 and r"\sqrt{2 \pi}" in tex3 and r"\int" in tex3

        # Recovered vector radicals leave zero unhandled vector paths on Page 6 (no false fallback)
        _, _, unhandled = _extract_page_primitives_full(page)
        assert not _has_unhandled_vector_path(unhandled, (250, 476, 333, 515))
        # An unexplained visible vector path inside a formula box triggers the fallback fuse
        assert _has_unhandled_vector_path([(260.0, 480.0, 270.0, 505.0)], (250, 476, 333, 515))
    finally:
        doc.close()


def test_top_level_model_type_exports_and_compat():
    import rapid_doc
    from rapid_doc import EngineType, FormulaModelType, LayoutModelType, TableModelType
    from rapid_doc.model.common.session import EngineType as LegacyEngineType
    from rapid_doc.model.formula.rapid_formula_self import ModelType as LegacyFormulaModelType
    from rapid_doc.model.layout.rapid_layout_self import ModelType as LegacyLayoutModelType
    from rapid_doc.model.table.rapid_table_self import ModelType as LegacyTableModelType

    assert LayoutModelType is LegacyLayoutModelType
    assert FormulaModelType is LegacyFormulaModelType
    assert TableModelType is LegacyTableModelType
    assert EngineType is LegacyEngineType
    assert FormulaModelType.RAPID_FORMULA_PDF.value == "rapid_formula_pdf"
    assert "LayoutModelType" in rapid_doc.__all__
    assert "FormulaModelType" in rapid_doc.__all__
    assert "TableModelType" in rapid_doc.__all__
    assert "EngineType" in rapid_doc.__all__


def test_pdf_only_disabled_mode_skips_recognized_and_table_formulas():
    from rapid_doc.backend.pipeline.layout_recovery import disabled_region_text
    from rapid_doc.utils.enum_class import CategoryId

    def poly(x0, y0, x1, y1):
        return [x0, y0, x1, y0, x1, y1, x0, y1]

    layout = [
        {"category_id": CategoryId.InterlineEquation_YOLO, "poly": poly(0, 0, 100, 40), "latex": "a + b"},
        {"category_id": CategoryId.InterlineEquation_YOLO, "poly": poly(0, 50, 100, 90)},
        {"category_id": CategoryId.TableBody, "poly": poly(0, 100, 200, 200)},
        {"category_id": CategoryId.InterlineEquation_YOLO, "poly": poly(20, 120, 120, 150)},
    ]
    modes = {
        CategoryId.InterlineEquation_Layout: "both",
        CategoryId.InterlineEquation_YOLO: "both",
    }
    pending = list(
        disabled_region_text(
            layout,
            modes,
            pdf={},
            scale=1.0,
            native=False,
            skip_recognized=True,
            skip_inside_tables=True,
        )
    )
    assert len(pending) == 1
    assert pending[0] is layout[1]
    assert layout[0]["latex"] == "a + b"
    assert "disabled_mode" not in layout[0]
    assert layout[1]["disabled_mode"] == "both"
    assert "disabled_mode" not in layout[3]

    # Image mode produces no OCR pending regions, only tags unresolved display formula
    layout2 = [
        {"category_id": CategoryId.InterlineEquation_YOLO, "poly": poly(0, 50, 100, 90)},
    ]
    pending2 = list(
        disabled_region_text(
            layout2,
            {CategoryId.InterlineEquation_YOLO: "image"},
            pdf={},
            scale=1.0,
            native=False,
            skip_recognized=True,
            skip_inside_tables=True,
        )
    )
    assert pending2 == []
    assert layout2[0]["disabled_mode"] == "image"
