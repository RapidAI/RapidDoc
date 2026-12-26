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


def test_glyph_and_structure_risk():
    import numpy as np
    from rapid_doc.model.formula.rapid_formula_pdf import _formula_risk

    logits = np.array([[8., 0., 0.]])
    node = dict(kind="char", font="MSAM10", char="O", latex_sym="O", env="")

    def risk(n, scores=logits):
        return _formula_risk([n], [-1], ["root"], 1, scores, logits)

    assert risk(node) == "glyph_conflict"
    assert risk(dict(node, char="ℏ", latex_sym=r"\}")) == "glyph_conflict"
    assert risk(dict(node, char=">", latex_sym=">")) == "glyph_conflict"
    assert risk(dict(node, char="≳", latex_sym="&", font="txsym")) == "glyph_conflict"
    assert risk(dict(node, font="CMR10")) == ""
    assert risk(dict(node, font="CMR10"), np.zeros_like(logits)) == "ambiguous_glyph"
    assert risk(dict(node, kind="bar")) == "incomplete_fraction"
    assert risk(dict(node, kind="rad")) == "incomplete_radical"
    for kind in ("over", "under", "accent", "botaccent"):
        assert risk(dict(node, kind=kind)) == "incomplete_accent"


def test_pdf_serialization_and_matrix_risk():
    from rapid_doc.model.formula.rapid_formula_pdf import _output_risk, _ragged_matrix

    assert not _output_risk(r"f(x) \in (0,1]", [], [], [])
    assert not _output_risk(r"\left\{ x \right.", [], [], [])
    assert _output_risk(r"a \tan ( x )", [], [], []) == "ambiguous_function"
    assert not _output_risk("P", [dict(kind="empty", char=""), dict(kind="char", char="P")],
                            [-1, 0], ["root", "sub"])
    for bad in ("x)", "[x", r"\{x)", "f(x]", r"\left\lfloor x \right]"):
        assert _output_risk(bad, [], [], []) == "unbalanced_delimiter"
    mark = dict(kind="accent", char="˙")
    assert _output_risk("W", [mark], [-1], ["root"]) == "missing_symbol"
    assert not _output_risk(r"\dot{\hat{W}}", [mark], [-1], ["root"])
    assert _output_risk(r"\int x", [dict(kind="char", char="∫")] * 2, [-1, 0], ["root", "right"]) == "missing_symbol"
    assert _output_risk("x", [dict(kind="char", char="2")] * 2, [-1, 0], ["root", "sup"]) == "missing_script"
    cells = [dict(env="bmatrix")] + [dict(env="")] * 3
    assert _ragged_matrix(cells[:3], [-1, 0, 0], ["root", "cellr", "celld"])
    assert not _ragged_matrix(cells, [-1, 0, 0, 2], ["root", "cellr", "celld", "cellr"])


def test_pdf_equivalent_notation_and_fragments():
    from rapid_doc.model.formula.rapid_formula_pdf import _output_risk

    def check(tex, source="", fallback=True):
        nodes = [dict(kind="char", char=ch) for ch in source]
        return _output_risk(tex, nodes, [-1] * len(nodes), ["root"] * len(nodes), allow_fallback=fallback)

    for tex in (r"\left. \frac{df}{dx} \right|_{x=0}", r"\left| x \right.",
                r"\left. f \right\vert", r"\left\| A \right.", r"\left|x\right|",
                r"\left\langle x \right|", r"\left| x \right\rangle", r"\left. f \right\rfloor"):
        assert not check(tex)
    assert not check(r"\widehat{AB} + \widetilde{AB}", "ˆ˜")
    assert not check(r"\iint x", "∫∫")
    assert not check(r"\int\int x", "∬")
    assert check(r"\iint x", "∫") == "missing_symbol"
    assert check(r"\int x", "∫∫", False) == "missing_symbol"
    assert not check("( x +", "(x+")
    assert check("G^{[1}", "G[1") == "unbalanced_delimiter"
    assert not check("G^{[1]}", "G[1]")
    assert check(r"y / \in B") == "ambiguous_negation"
    assert not check(r"y / \int f")
    assert not check(r"y / \in B", fallback=False)
    assert check("x )", "(x)") == "unbalanced_delimiter"
    assert check("x ]", "x)") == "unbalanced_delimiter"
    assert check("(x]", "(x]", False) == "unbalanced_delimiter"
    assert not check("x )", "x", False)


def test_kind_ambiguity_and_pdf_only_policy():
    import numpy as np
    from rapid_doc.model.formula.rapid_formula_pdf import _formula_risk

    literal = dict(kind="char", char="x", latex_sym="x", font="CMR10", env="")
    sure = np.log([[.98, .01, .01]])
    split = np.log([[.48, .47, .05]])

    def risk(node, sym, kind, fallback=True):
        return _formula_risk([node], [-1], ["root"], 1, sym, kind, allow_fallback=fallback)

    assert not risk(literal, sure, split)
    assert risk(literal, sure, np.log([[.48, .05, .47]])) == "ambiguous_glyph"
    assert risk(dict(literal, char="+", latex_sym="+"), sure, split) == "ambiguous_glyph"
    assert risk(literal, split, sure) == "ambiguous_glyph"
    assert not risk(literal, split, sure, False)
    assert risk(dict(literal, kind="bar"), sure, split, False) == "incomplete_fraction"
    assert risk(dict(literal, char="∇"), sure, split, False) == "glyph_conflict"


def test_image_overlap_and_backdrop():
    from rapid_doc.model.formula.rapid_formula_pdf import _image_blocks_formula
    region = (10, 10, 30, 20)
    assert not _image_blocks_formula((29.9, 10, 70, 20), False, region)
    assert not _image_blocks_formula((0, 0, 100, 100), True, region)
    assert _image_blocks_formula((0, 0, 100, 100), False, region)
    assert _image_blocks_formula((20, 10, 70, 20), True, region)


def test_lazy_hybrid_model_and_offline_fallback(monkeypatch):
    from rapid_doc.model.formula import rapid_formula_model as api

    visual = MagicMock()
    monkeypatch.setattr(api, "RapidFormula", visual)
    loader = MagicMock(side_effect=FileNotFoundError("offline"))
    monkeypatch.setattr(api.RapidFormulaPdfModel, "__init__", loader)
    engine = api.RapidFormulaModel()
    page = {"_source_pdf_bytes": b"%PDF-", "_source_page_index": 0}
    inline = {"pdf_page": page, "formula_res": {"category_id": 13}}
    display = dict(inline, formula_res={"category_id": 14})
    assert api.RapidFormulaPdfModel.eligible(display)
    assert api.RapidFormulaPdfModel.eligible(display, allow_fallback=False)
    engine.predict_pdf_entries([dict(display, formula_tag="(1)"), dict(inline, ocr_enable=True), dict(inline, rotated=True)])
    loader.assert_not_called()
    assert engine.predict_pdf_entries([display]) == [("", False, "model_unavailable")]
    assert engine.latex_engine is visual.return_value
    engine.predict_pdf_entries([inline])
    loader.assert_called_once()
    with pytest.raises(FileNotFoundError):
        api.RapidFormulaModel({"pdf_model_dir_or_path": "absent.onnx"})
    with pytest.raises(FileNotFoundError):
        api.RapidFormulaModel({"model_type": "rapid_formula_pdf"})


def test_mixed_image_and_local_hidden_text_fall_back():
    # Reuse one image XObject as stationery, then as a small formula overlay.
    import io

    content = (
        b"q 100 0 0 60 0 40 cm /Im Do Q "
        b"BT /F1 12 Tf 10 90 Td (Formula) Tj 0 -14 Td (Example) Tj "
        b"0 -14 Td (y =) Tj 0 -20 Td (a =) Tj 20 0 Td 3 Tr (b) Tj ET "
        b"q 25 0 0 12 30 60 cm /Im Do Q q 2 0 0 2 70 40 cm /Outer Do Q"
    )
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 100] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> /XObject << /Im 6 0 R /Outer 7 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray "
        b"/BitsPerComponent 8 /Length 1 >>\nstream\n\x00\nendstream",
        b"<< /Type /XObject /Subtype /Form /BBox [0 0 20 20] /Resources << /XObject << /Inner 8 0 R >> >> "
        b"/Length 9 >>\nstream\n/Inner Do\nendstream",
        b"<< /Type /XObject /Subtype /Form /BBox [0 0 10 10] /Matrix [1 0 0 1 3 4] "
        b"/Length 14 >>\nstream\n1 1 5 0.4 re f\nendstream",
    ]
    pdf = io.BytesIO()
    pdf.write(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(pdf.tell())
        pdf.write(b"%d 0 obj\n" % i + obj + b"\nendobj\n")
    xref = pdf.tell()
    pdf.write(b"xref\n0 9\n0000000000 65535 f \n")
    for offset in offsets:
        pdf.write(b"%010d 00000 n \n" % offset)
    pdf.write(b"trailer << /Size 9 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % xref)
    with pdfium.PdfDocument(pdf.getvalue()) as doc:
        _, rules = extract_page_primitives(doc[0])
        rule, = rules
        left, top, right, bottom = rule["bbox"]
        assert (left, (top + bottom) / 2, right) == pytest.approx((78, 49.6, 88), abs=0.01)
    page = {"_source_pdf_bytes": pdf.getvalue(), "_source_page_index": 0}
    entries = [dict(pdf_page=page, crop_bounds=b, scale=1, formula_res={"category_id": kind})
               for kind, b in [(13, (8, 26, 60, 41)), (14, (8, 46, 60, 61)), (14, (8, 0, 65, 12))]]
    model = object.__new__(RapidFormulaPdfModel)
    model.predict_region = MagicMock(return_value=("ok", True, {"reason": "ok"}))
    results = model.predict_pdf_entries(entries, tqdm_enable=False)
    assert [r[2] for r in results] == ["image_or_hidden_text", "image_or_hidden_text", "ok"]
    model.predict_region.assert_called_once()
    assert [r[2] for r in model.predict_pdf_entries(entries, allow_fallback=False, tqdm_enable=False)] == [
        "image_or_hidden_text", "image_or_hidden_text", "ok"
    ]
    assert model.predict_region.call_args.kwargs["allow_fallback"] is False


@pytest.mark.skipif(not LOCAL_MODEL.is_file(), reason="local PDF weights missing")
def test_real_formula_conflicts_and_legacy_operator():
    engine = RapidFormulaPdfModel(LOCAL_MODEL)
    for name, page_index, bounds, reason in [
        ("demo1", 2, (434.16, 497.52, 453.24, 510.12), "glyph_conflict"),
        ("demo2", 2, (340.2, 134.28, 533.52, 162.36), "operator_script"),
        ("demo1", 3, (282.96, 279.36, 398.88, 310.32), "ok"),
    ]:
        with pdfium.PdfDocument(ROOT / "demo" / "pdfs" / (name + ".pdf")) as doc:
            page = doc[page_index]
            text, ok, info = engine.predict_region(page, *extract_page_primitives(page), bounds)
            assert info["reason"] == reason
            assert info["ok"] == ok == (reason == "ok")
            if ok:
                assert "i - 1" in text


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

    # Broken custom-encoded font glyph (e.g. AdvMathSymb 'ð' -> '(') tagged as text prefers decoded latex_sym
    garbled_text_nodes = [
        {"char": "\u00f0", "bbox": [0, 0, 5, 8], "size": 10.0, "kind": "text", "font_cmd": "", "env": "", "latex_sym": "("},
        {"char": "S", "bbox": [6, 0, 11, 8], "size": 10.0, "kind": "text", "font_cmd": "", "env": "", "latex_sym": "S"},
        {"char": "\u201c", "bbox": [12, 0, 16, 8], "size": 10.0, "kind": "text", "font_cmd": "", "env": "", "latex_sym": "<PASSTHROUGH>"},
        {"char": "中", "bbox": [18, 0, 26, 8], "size": 10.0, "kind": "text", "font_cmd": "", "env": "", "latex_sym": "x"},
    ]
    latex8, diag8 = tree_to_latex(garbled_text_nodes, [-1, 0, 1, 2], ["root", "right", "right", "right"])
    assert diag8["ok"] is True
    assert latex8 == "( \\text{S\u201c中}"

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


def test_single_image_rejects_pdf_model_before_loading(monkeypatch):
    from rapid_doc import FormulaModelType, RapidFormula
    from rapid_doc.model.formula.rapid_formula_self import main

    def unexpected_load(*args):
        pytest.fail("PDF-only mode must be rejected before model loading")

    monkeypatch.setattr(main.ModelProcessor, "get_model_path", unexpected_load)
    for model_type in ("rapid_formula_pdf", FormulaModelType.RAPID_FORMULA_PDF):
        with pytest.raises(ValueError, match="requires PDF glyphs.*RapidDoc"):
            RapidFormula(model_type=model_type)
