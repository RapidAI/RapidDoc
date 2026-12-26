# Copyright (c) RapidAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""RapidFormula-PDF: clean-room Apache-2.0 born-digital PDF formula recognizer.

Extracts character geometry, thin horizontal vector rules, and 24x24 glyph ink
bitmaps directly from born-digital PDFs via PDFium (pypdfium2), runs the
non-autoregressive 2D-geometry Transformer ONNX model, decodes a constrained
maximum spanning tree (Chu-Liu-Edmonds), and serializes balanced LaTeX with
native CJK passthrough.
"""

from __future__ import annotations

import ctypes
import json
import math
import re
import unicodedata
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from loguru import logger
from tqdm import tqdm

from rapid_doc.backend.ort_runtime import auto_device, create_model_session, requested_device
from rapid_doc.model.common.session import engine_config
from rapid_doc.model.formula.rapid_formula_self.model_handler.utils import ModelProcessor
from rapid_doc.model.formula.rapid_formula_self.utils.typings import ModelType
from rapid_doc.utils import PyPDFium2Parser
from rapid_doc.utils.enum_class import CategoryId
from rapid_doc.utils.pdfium_guard import close_pdfium_child, close_pdfium_document

# ---------------------------------------------------------------------------
# Schema constants
# ---------------------------------------------------------------------------

RELATIONS = (
    "root",       # 0: root of equation (attached to virtual root 0)
    "right",      # 1: next horizontal atom on same baseline
    "after",      # 2: atom following a grid or rule-less fraction head
    "sup",        # 3: superscript
    "sub",        # 4: subscript
    "above",      # 5: upper limit / overset
    "below",      # 6: lower limit / underset
    "num",        # 7: fraction numerator
    "den",        # 8: fraction denominator
    "radicand",   # 9: expression inside radical
    "index",      # 10: radical root degree (nth root)
    "accentee",   # 11: base under an accent
    "overbase",   # 12: base under overline/overbrace
    "underbase",  # 13: base under underline/underbrace
    "extend",     # 14: extra glyph piece of a multi-piece symbol/delimiter
    "lfence",     # 15: left delimiter of generalized fraction / fenced grid
    "rfence",     # 16: right delimiter of generalized fraction / fenced grid
    "cellr",      # 17: next grid cell to the right
    "celld",      # 18: first grid cell of next row below
)
REL2ID = {r: i for i, r in enumerate(RELATIONS)}

KINDS = (
    "char",
    "text",
    "cjk",
    "bar",
    "rad",
    "accent",
    "botaccent",
    "over",
    "under",
    "fence_l",
    "fence_m",
    "fence_r",
    "atop",
    "empty",
    "brace_over",
    "brace_under",
    "op",
)

FONT_CMDS = (
    "",
    "mathrm",
    "mathbf",
    "mathit",
    "mathsf",
    "mathtt",
    "mathbb",
    "mathcal",
    "mathscr",
    "mathfrak",
    "boldsymbol",
)

ENVS = (
    "",
    "aligned",
    "gathered",
    "cases",
    "matrix",
    "pmatrix",
    "bmatrix",
    "Bmatrix",
    "vmatrix",
    "Vmatrix",
    "smallmatrix",
    "array",
    "substack",
)

CHAR_PAD = 0
CHAR_ROOT = 1
CHAR_SLOT = 2
CHAR_RULE = 3
CHAR_MISSING = 4
CHAR_CJK = 5
CHAR_BASE = 6

CANONICAL_SYMBOLS = (
    "<PASSTHROUGH>",
    *list("abcdefghijklmnopqrstuvwxyz"),
    *list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
    *list("0123456789"),
    r"\alpha", r"\beta", r"\gamma", r"\delta", r"\epsilon", r"\varepsilon",
    r"\zeta", r"\eta", r"\theta", r"\vartheta", r"\iota", r"\kappa",
    r"\lambda", r"\mu", r"\nu", r"\xi", r"\pi", r"\varpi",
    r"\rho", r"\varrho", r"\sigma", r"\varsigma", r"\tau", r"\upsilon",
    r"\phi", r"\varphi", r"\chi", r"\psi", r"\omega",
    r"\Gamma", r"\Delta", r"\Theta", r"\Lambda", r"\Xi", r"\Pi",
    r"\Sigma", r"\Upsilon", r"\Phi", r"\Psi", r"\Omega",
    "+", "-", r"\pm", r"\mp", r"\times", r"\div", r"\cdot", r"\ast",
    r"\star", r"\circ", r"\bullet", r"\oplus", r"\ominus", r"\otimes",
    r"\oslash", r"\odot", r"\cap", r"\cup", r"\vee", r"\wedge",
    r"\setminus", r"\wr", r"\dagger", r"\ddagger", r"\triangleleft", r"\triangleright",
    "=", "<", ">", r"\le", r"\ge", r"\neq", r"\approx", r"\equiv",
    r"\sim", r"\simeq", r"\cong", r"\propto", r"\ll", r"\gg",
    r"\subset", r"\supset", r"\subseteq", r"\supseteq", r"\in", r"\ni",
    r"\notin", r"\perp", r"\parallel", r"\mid", r"\vdash", r"\models",
    r"\prec", r"\succ", r"\preceq", r"\succeq", r"\asymp", r"\doteq",
    r"\leftarrow", r"\rightarrow", r"\leftrightarrow",
    r"\Leftarrow", r"\Rightarrow", r"\Leftrightarrow",
    r"\uparrow", r"\downarrow", r"\mapsto", r"\to", r"\gets",
    r"\longrightarrow", r"\longleftarrow", r"\Longrightarrow", r"\Longleftarrow",
    r"\hookrightarrow", r"\rightharpoonup", r"\nearrow", r"\searrow",
    r"\sum", r"\prod", r"\coprod", r"\int", r"\iint", r"\iiint", r"\oint",
    r"\bigcup", r"\bigcap", r"\bigoplus", r"\bigotimes", r"\bigvee", r"\bigwedge",
    "(", ")", "[", "]", r"\{", r"\}", "|", r"\|",
    r"\langle", r"\rangle", r"\lfloor", r"\rfloor", r"\lceil", r"\rceil",
    "/", r"\backslash", ",", ".", ";", ":", "!", "?", "'",
    r"\ldots", r"\cdots", r"\vdots", r"\ddots", r"\dots",
    r"\hat", r"\tilde", r"\bar", r"\vec", r"\dot", r"\ddot", r"\check",
    r"\breve", r"\acute", r"\grave", r"\widehat", r"\widetilde",
    r"\infty", r"\partial", r"\nabla", r"\forall", r"\exists", r"\neg",
    r"\emptyset", r"\varnothing", r"\aleph", r"\hbar", r"\ell", r"\wp",
    r"\Re", r"\Im", r"\angle", r"\triangle", r"\square", r"\prime",
    r"\top", r"\bot", r"\flat", r"\natural", r"\sharp", r"\clubsuit",
    r"\sqrt", r"\degree", "%", "&", "#", "$", "_", "^",
)

UNICODE_TO_LATEX = {
    "\u03b1": r"\alpha", "\u03b2": r"\beta", "\u03b3": r"\gamma", "\u03b4": r"\delta",
    "\u03b5": r"\varepsilon", "\u03f5": r"\epsilon", "\u03b6": r"\zeta", "\u03b7": r"\eta",
    "\u03b8": r"\theta", "\u03d1": r"\vartheta", "\u03b9": r"\iota", "\u03ba": r"\kappa",
    "\u03bb": r"\lambda", "\u03bc": r"\mu", "\u03bd": r"\nu", "\u03be": r"\xi",
    "\u03c0": r"\pi", "\u03d6": r"\varpi", "\u03c1": r"\rho", "\u03f1": r"\varrho",
    "\u03c3": r"\sigma", "\u03c2": r"\varsigma", "\u03c4": r"\tau", "\u03c5": r"\upsilon",
    "\u03c6": r"\varphi", "\u03d5": r"\phi", "\u03c7": r"\chi", "\u03c8": r"\psi",
    "\u03c9": r"\omega",
    "\u0393": r"\Gamma", "\u0394": r"\Delta", "\u0398": r"\Theta", "\u039b": r"\Lambda",
    "\u039e": r"\Xi", "\u03a0": r"\Pi", "\u03a3": r"\Sigma", "\u03a5": r"\Upsilon",
    "\u03a6": r"\Phi", "\u03a8": r"\Psi", "\u03a9": r"\Omega",
    "\u2212": "-", "\u00b1": r"\pm", "\u2213": r"\mp", "\u00d7": r"\times",
    "\u00f7": r"\div", "\u22c5": r"\cdot", "\u00b7": r"\cdot", "\u2217": r"\ast",
    "\u2218": r"\circ", "\u2219": r"\bullet", "\u2295": r"\oplus", "\u2296": r"\ominus",
    "\u2297": r"\otimes", "\u2298": r"\oslash", "\u2299": r"\odot",
    "\u2229": r"\cap", "\u222a": r"\cup", "\u2228": r"\vee", "\u2227": r"\wedge",
    "\u2216": r"\setminus", "\u2264": r"\le", "\u2265": r"\ge", "\u2260": r"\neq",
    "\u2248": r"\approx", "\u2261": r"\equiv", "\u223c": r"\sim", "\u2243": r"\simeq",
    "\u2245": r"\cong", "\u221d": r"\propto", "\u226a": r"\ll", "\u226b": r"\gg",
    "\u2282": r"\subset", "\u2283": r"\supset", "\u2286": r"\subseteq", "\u2287": r"\supseteq",
    "\u2208": r"\in", "\u220b": r"\ni", "\u2209": r"\notin", "\u22a5": r"\perp",
    "\u2225": r"\parallel", "\u2223": r"\mid", "\u22a2": r"\vdash", "\u22a8": r"\models",
    "\u227a": r"\prec", "\u227b": r"\succ", "\u227c": r"\preceq", "\u227d": r"\succeq",
    "\u2190": r"\leftarrow", "\u2192": r"\rightarrow", "\u2194": r"\leftrightarrow",
    "\u21d0": r"\Leftarrow", "\u21d2": r"\Rightarrow", "\u21d4": r"\Leftrightarrow",
    "\u2191": r"\uparrow", "\u2193": r"\downarrow", "\u21a6": r"\mapsto",
    "\u2211": r"\sum", "\u220f": r"\prod", "\u2210": r"\coprod",
    "\u222b": r"\int", "\u222c": r"\iint", "\u222d": r"\iiint", "\u222e": r"\oint",
    "\u22c3": r"\bigcup", "\u22c2": r"\bigcap", "\u2a01": r"\bigoplus", "\u2a02": r"\bigotimes",
    "\u27e8": r"\langle", "\u27e9": r"\rangle", "\u2329": r"\langle", "\u232a": r"\rangle",
    "\u230a": r"\lfloor", "\u230b": r"\rfloor", "\u2308": r"\lceil", "\u2309": r"\rceil",
    "\u2016": r"\|", "\u221e": r"\infty", "\u2202": r"\partial", "\u2207": r"\nabla",
    "\u2200": r"\forall", "\u2203": r"\exists", "\u00ac": r"\neg",
    "\u2205": r"\emptyset", "\u2135": r"\aleph", "\u210f": r"\hbar", "\u2113": r"\ell",
    "\u2118": r"\wp", "\u211c": r"\Re", "\u2111": r"\Im", "\u2220": r"\angle",
    "\u2032": r"\prime", "\u22a4": r"\top", "\u221a": r"\sqrt",
    "\u2026": r"\ldots", "\u22ef": r"\cdots", "\u22ee": r"\vdots", "\u22f1": r"\ddots",
    "\u00b0": r"^{\circ}",
    "\u2206": r"\Delta", "\u2126": r"\Omega", "\u00b5": r"\mu",
}

ACCENT_CMDS = {
    "^": r"\hat", "\u02c6": r"\hat", "\u0302": r"\hat",
    "~": r"\tilde", "\u02dc": r"\tilde", "\u0303": r"\tilde",
    "\u00af": r"\bar", "\u0304": r"\bar", "-": r"\bar",
    "\u2192": r"\vec", "\u20d7": r"\vec",
    "\u02d9": r"\dot", "\u0307": r"\dot",
    "\u00a8": r"\ddot", "\u0308": r"\ddot",
    "\u02c7": r"\check", "\u030c": r"\check",
    "\u02d8": r"\breve", "\u0306": r"\breve",
    "\u00b4": r"\acute", "\u0301": r"\acute",
    "\u0060": r"\grave", "\u0300": r"\grave",
}

NAMED_OPS = frozenset({
    "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan",
    "sinh", "cosh", "tanh", "log", "ln", "exp", "lim", "limsup", "liminf",
    "sup", "inf", "max", "min", "arg", "det", "dim", "ker", "Pr", "gcd",
})

TEX_SPECIAL_TEXT = {
    "#": r"\#", "$": r"\$", "%": r"\%", "&": r"\&",
    "_": r"\_", "{": r"\{", "}": r"\}",
    "\\": r"\textbackslash{}", "^": r"\^{}", "~": r"\~{}",
}

MATH_SPECIAL_ESCAPE = {
    "%": r"\%",
    "#": r"\#",
    "$": r"\$",
    "&": r"\&",
    "_": r"\_",
    "^": r"\^{}",
    "~": r"\sim",
    r"\degree": r"^{\circ}",
}

VALID_DELIMITERS = frozenset({
    "(", ")", "[", "]", r"\{", r"\}", "|", r"\|", "/", r"\backslash", ".",
    r"\langle", r"\rangle", r"\lfloor", r"\rfloor", r"\lceil", r"\rceil",
    r"\uparrow", r"\downarrow", "<", ">",
})

UNARY_MATH_CMDS = frozenset({
    r"\sqrt", r"\hat", r"\tilde", r"\bar", r"\vec", r"\dot", r"\ddot",
    r"\check", r"\breve", r"\acute", r"\grave", r"\widehat", r"\widetilde",
})

FPDF_PAGEOBJ_TEXT = 1
FPDF_PAGEOBJ_PATH = 2
FPDF_PAGEOBJ_IMAGE = 3
FPDF_PAGEOBJ_FORM = 5
FPDF_TEXTRENDERMODE_INVISIBLE = 3


def use_pdf_formula_fastpath(formula_config: Optional[Dict[str, Any]]) -> bool:
    """Return True when RapidFormula-PDF vector fast-path is enabled (default True)."""
    cfg = formula_config or {}
    if cfg.get("enable") is False or cfg.get("custom_model") is not None:
        return False
    model_type = cfg.get("model_type")
    if model_type in (ModelType.RAPID_FORMULA_PDF, ModelType.RAPID_FORMULA_PDF.value):
        return True
    return bool(cfg.get("pdf_fastpath", True))


def is_cjk_char(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch[0])
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x3000 <= cp <= 0x303F
        or 0xFF00 <= cp <= 0xFFEF
    )


def _is_protected_cjk(ch: str) -> bool:
    """Return True for CJK ideographs and punctuation (。、) that sym_logits must never overwrite."""
    if not ch:
        return False
    cp = ord(ch[0])
    return 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or cp in (0x3001, 0x3002)


def is_missing_char(ch: Optional[str]) -> bool:
    if not ch:
        return True
    cp = ord(ch[0])
    return cp < 0x20 or cp == 0xFFFD or (0xE000 <= cp <= 0xF8FF) or cp >= 0xF0000


# ---------------------------------------------------------------------------
# PDFium extraction & dual-layer OCR scan gating
# ---------------------------------------------------------------------------

def _obj_bounds_tl(obj: Any, page_h: float) -> Optional[Tuple[float, float, float, float]]:
    l, b, r, t = ctypes.c_float(), ctypes.c_float(), ctypes.c_float(), ctypes.c_float()
    if not pdfium_c.FPDFPageObj_GetBounds(obj, ctypes.byref(l), ctypes.byref(b), ctypes.byref(r), ctypes.byref(t)):
        return None
    return (float(l.value), float(page_h - t.value), float(r.value), float(page_h - b.value))


def _rect_intersects(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> bool:
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def _image_blocks_formula(box, behind, region):
    # Edge contact/rounding isn't image content. A large image painted before
    # the text and fully enclosing this region is likely page stationery.
    dx = min(box[2], region[2]) - max(box[0], region[0])
    dy = min(box[3], region[3]) - max(box[1], region[1])
    if min(dx, dy) <= 0.25:
        return False
    return not (behind and box[0] <= region[0] and box[1] <= region[1]
                and box[2] >= region[2] and box[3] >= region[3])


def _get_font_info(textpage: Any, char_idx: int) -> Tuple[str, int]:
    flags = ctypes.c_int(0)
    n_bytes = pdfium_c.FPDFText_GetFontInfo(textpage, char_idx, None, 0, ctypes.byref(flags))
    if n_bytes <= 1:
        return "", int(flags.value)
    buf = ctypes.create_string_buffer(n_bytes)
    pdfium_c.FPDFText_GetFontInfo(textpage, char_idx, buf, n_bytes, ctypes.byref(flags))
    return buf.value.decode("utf-8", errors="ignore"), int(flags.value)


def check_page_born_digital(
    page: pdfium.PdfPage,
    bbox_pt: Optional[Tuple[float, float, float, float]] = None,
) -> Tuple[bool, str]:
    """Gate out scanned PDFs and dual-layer hidden-OCR PDFs (TextRenderMode == 3)."""
    pw, ph = page.get_size()
    page_area = max(pw * ph, 1.0)
    clip = bbox_pt if bbox_pt is not None else (0.0, 0.0, pw, ph)

    max_img_cov = 0.0
    total_text_objs = 0
    invisible_text_objs = 0

    n_objs = pdfium_c.FPDFPage_CountObjects(page)
    for idx in range(n_objs):
        obj = pdfium_c.FPDFPage_GetObject(page, idx)
        otype = pdfium_c.FPDFPageObj_GetType(obj)
        bounds = _obj_bounds_tl(obj, ph)
        if bounds is None:
            continue

        if otype == FPDF_PAGEOBJ_IMAGE:
            ix0, iy0 = max(0.0, bounds[0]), max(0.0, bounds[1])
            ix1, iy1 = min(pw, bounds[2]), min(ph, bounds[3])
            cov = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0) / page_area
            if cov > max_img_cov:
                max_img_cov = cov

        elif otype == FPDF_PAGEOBJ_TEXT and _rect_intersects(bounds, clip):
            total_text_objs += 1
            rmode = pdfium_c.FPDFTextObj_GetTextRenderMode(obj)
            if rmode == FPDF_TEXTRENDERMODE_INVISIBLE:
                invisible_text_objs += 1

    if invisible_text_objs > 0 and total_text_objs > 0 and (invisible_text_objs / total_text_objs) >= 0.30:
        return False, "dual_layer_ocr_invisible_text"
    if max_img_cov >= 0.80:
        return False, "full_page_image_scan"
    if total_text_objs == 0:
        return False, "no_text_layer"
    return True, "ok"


def _is_legacy_symbol_font(font_name: str) -> bool:
    """Return True for legacy non-Unicode symbol fonts (e.g., SymbolMT, MT-Extra) where codepoints lie."""
    f = (font_name or "").lower()
    if "+" in f:
        f = f.split("+", 1)[1]
    return f.startswith(("symbol", "mtextra", "mt-extra", "wingding", "webding"))


def _is_visible_path(obj: Any) -> bool:
    """Return True if a PDFium path object paints visible non-white ink."""
    fill_mode, stroke = ctypes.c_int(0), ctypes.c_int(0)
    if not pdfium_c.FPDFPath_GetDrawMode(obj, ctypes.byref(fill_mode), ctypes.byref(stroke)):
        return True
    if fill_mode.value == 0 and stroke.value == 0:
        return False
    r, g, b, a = ctypes.c_uint(0), ctypes.c_uint(0), ctypes.c_uint(0), ctypes.c_uint(0)
    if fill_mode.value != 0 and pdfium_c.FPDFPageObj_GetFillColor(
        obj, ctypes.byref(r), ctypes.byref(g), ctypes.byref(b), ctypes.byref(a)
    ):
        if a.value > 10 and min(r.value, g.value, b.value) < 235:
            return True
    if stroke.value != 0 and pdfium_c.FPDFPageObj_GetStrokeColor(
        obj, ctypes.byref(r), ctypes.byref(g), ctypes.byref(b), ctypes.byref(a)
    ):
        if a.value > 10 and min(r.value, g.value, b.value) < 235:
            return True
    return False


def _collect_paths_from_container(
    container: Any,
    is_form: bool,
    page_w: float,
    page_h: float,
    rules: List[Dict[str, Any]],
    strokes: List[Tuple[float, float, float, float]],
    other_paths: List[Tuple[float, float, float, float]],
    depth: int = 0,
    blocked=None,
    form_bounds=None,
    transform=(1.0, 1.0, 0.0, 0.0),
    images=None,
) -> None:
    if depth > 4:
        if blocked is not None and form_bounds is not None:
            blocked.append(form_bounds)
        return
    count = (
        pdfium_c.FPDFFormObj_CountObjects(container)
        if is_form
        else pdfium_c.FPDFPage_CountObjects(container)
    )
    sx, sy, tx, ty = transform
    seen_content = False
    for idx in range(count):
        obj = (
            pdfium_c.FPDFFormObj_GetObject(container, idx)
            if is_form
            else pdfium_c.FPDFPage_GetObject(container, idx)
        )
        otype = pdfium_c.FPDFPageObj_GetType(obj)
        if otype in (FPDF_PAGEOBJ_TEXT, FPDF_PAGEOBJ_FORM):
            seen_content = True
        if otype == FPDF_PAGEOBJ_FORM:
            # PDFium returns child paths in form-local bottom-left coordinates.
            bounds = form_bounds or _obj_bounds_tl(obj, page_h)
            mat = pdfium_c.FS_MATRIX()
            if (not pdfium_c.FPDFPageObj_GetMatrix(obj, ctypes.byref(mat))
                    or mat.b or mat.c or mat.a <= 0 or mat.d <= 0):
                if blocked is not None and bounds is not None:
                    blocked.append(bounds)
                continue
            _collect_paths_from_container(
                obj, True, page_w, page_h, rules, strokes, other_paths, depth + 1,
                blocked, bounds, (sx * mat.a, sy * mat.d, sx * mat.e + tx, sy * mat.f + ty),
                images,
            )
        elif otype == FPDF_PAGEOBJ_IMAGE and images is not None and not is_form:
            box = _obj_bounds_tl(obj, page_h)
            if box is not None:
                area = max(0, min(page_w, box[2]) - max(0, box[0])) * max(0, min(page_h, box[3]) - max(0, box[1]))
                images.append((box, not seen_content and area >= 0.20 * page_w * page_h))
        elif blocked is not None and (
            otype == FPDF_PAGEOBJ_IMAGE or (
                otype == FPDF_PAGEOBJ_TEXT
                and pdfium_c.FPDFTextObj_GetTextRenderMode(obj) == FPDF_TEXTRENDERMODE_INVISIBLE
            )
        ):
            bounds = form_bounds or _obj_bounds_tl(obj, page_h)
            if bounds is not None:
                blocked.append(bounds)
        elif otype == FPDF_PAGEOBJ_PATH:
            bounds = _obj_bounds_tl(obj, page_h)
            if bounds is None or not _is_visible_path(obj):
                continue
            x0, y0, x1, y1 = bounds
            if is_form:
                x0, x1 = sx * x0 + tx, sx * x1 + tx
                y0, y1 = (page_h - (sy * (page_h - y) + ty) for y in (y0, y1))
            w = x1 - x0
            h = y1 - y0
            if w >= 2.0 and 0.0 <= h <= 3.5 and w > h * 2.2:
                lw = ctypes.c_float(0.0)
                pdfium_c.FPDFPageObj_GetStrokeWidth(obj, ctypes.byref(lw))
                y_mid = (y0 + y1) * 0.5
                half_h = max(h * 0.5, float(lw.value) * sy * 0.5, 0.25)
                rules.append({
                    "char": "-",
                    "font": "RULE",
                    "size": round(half_h * 2.0, 3),
                    "flags": 0,
                    "bbox": [round(x0, 3), round(y_mid - half_h, 3), round(x1, 3), round(y_mid + half_h, 3)],
                    "is_rule": True,
                })
            else:
                if 0.5 <= w <= 16.0 and 0.5 <= h <= 45.0:
                    strokes.append((x0, y0, x1, y1))
                # Record visible non-rule vector paths of symbol/glyph scale (exclude tiny specks and page frames).
                if max(w, h) >= 2.5 and w <= 0.7 * page_w and h <= 0.4 * page_h:
                    other_paths.append((x0, y0, x1, y1))


def _recover_vector_radicals(
    glyphs: List[Dict[str, Any]],
    rules: Sequence[Dict[str, Any]],
    strokes: Sequence[Tuple[float, float, float, float]],
) -> List[Tuple[float, float, float, float]]:
    """Synthesize radical glyph nodes for MathType-style vector-drawn √ hooks touching a rule's left end.

    Returns the full bounding boxes of recovered radicals so their constituent vector paths
    are not flagged as unhandled vector symbols.
    """
    covered_radicals: List[Tuple[float, float, float, float]] = []
    if not rules or not strokes:
        return covered_radicals
    for r in rules:
        rx0, ry0, rx1, ry1 = r["bbox"]
        if rx1 - rx0 < 4.0:
            continue
        diag = [
            s for s in strokes
            if abs(s[2] - rx0) <= 2.5 and abs(s[1] - ry0) <= 2.5 and (s[3] - s[1]) >= 5.0 and (s[2] - s[0]) <= 12.0
        ]
        if not diag:
            continue
        max_y1 = max(s[3] for s in diag)
        min_y0 = min(ry0, min(s[1] for s in diag))
        cluster = [
            s for s in strokes
            if (rx0 - 12.0) <= s[0] <= (rx0 + 1.5)
            and s[2] <= (rx0 + 2.5)
            and s[1] >= (min_y0 - 1.5)
            and s[3] <= (max_y1 + 2.0)
        ]
        if not cluster:
            continue
        hx0 = min(s[0] for s in cluster)
        hy0 = min(min_y0, min(s[1] for s in cluster))
        hx1 = max(rx0 + 0.5, max(s[2] for s in cluster))
        hy1 = max(max_y1, max(s[3] for s in cluster))
        covered_radicals.append((hx0 - 1.5, hy0 - 1.5, rx1 + 1.5, hy1 + 1.5))
        if any(
            not g.get("is_rule")
            and abs(((g["bbox"][0] + g["bbox"][2]) * 0.5) - ((hx0 + hx1) * 0.5)) <= 3.0
            and abs(((g["bbox"][1] + g["bbox"][3]) * 0.5) - ((hy0 + hy1) * 0.5)) <= 4.0
            for g in glyphs
        ):
            continue
        glyphs.append({
            "char": "\u221a",
            "font": "VectorRad",
            "size": round(max(hy1 - hy0, 6.0), 3),
            "flags": 0,
            "bbox": [round(hx0, 3), round(hy0, 3), round(hx1, 3), round(hy1, 3)],
            "is_rule": False,
        })
    return covered_radicals


def _extract_page_primitives_full(
    page: pdfium.PdfPage,
    blocked: Optional[List[Tuple[float, float, float, float]]] = None,
    images=None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Tuple[float, float, float, float]]]:
    """Extract glyphs, thin horizontal rules, and unexplained visible vector paths."""
    pw, ph = page.get_size()
    glyphs: List[Dict[str, Any]] = []

    textpage = page.get_textpage()
    try:
        n_chars = textpage.count_chars()
        i = 0
        while i < n_chars:
            cp = pdfium_c.FPDFText_GetUnicode(textpage, i)
            # A zero codepoint can still carry visible ink (e.g. CMEX left fence).
            char_idx = i
            if 0xD800 <= cp <= 0xDBFF and (i + 1) < n_chars:
                cp2 = pdfium_c.FPDFText_GetUnicode(textpage, i + 1)
                if 0xDC00 <= cp2 <= 0xDFFF:
                    cp = ((cp - 0xD800) << 10) + (cp2 - 0xDC00) + 0x10000
                    i += 2
                else:
                    i += 1
            else:
                i += 1

            c = chr(cp)
            # Never call c.isspace() on 0x09..0x0D: pdfLaTeX Type1 fonts (CMMI/CMEX)
            # encode real math glyphs (\alpha=0x0B, \beta=0x0C, \|=0x0D) there.
            # Variation selectors modify the preceding glyph, not another atom.
            if cp in (0x20, 0xA0) or 0xFE00 <= cp <= 0xFE0F or 0xE0100 <= cp <= 0xE01EF:
                continue
            try:
                left, bottom, right, top = textpage.get_charbox(char_idx, loose=False)
            except Exception:
                continue
            x0, y0, x1, y1 = float(left), float(ph - top), float(right), float(ph - bottom)
            if x1 - x0 <= 0.05 and y1 - y0 <= 0.05:
                continue
            raw_size = float(pdfium_c.FPDFText_GetFontSize(textpage, char_idx))
            mat = pdfium_c.FS_MATRIX()
            if pdfium_c.FPDFText_GetMatrix(textpage, char_idx, ctypes.byref(mat)):
                m_scale = math.hypot(float(mat.c), float(mat.d))
                size = raw_size * m_scale if m_scale > 1e-3 else raw_size
            else:
                size = raw_size
            font_name, flags = _get_font_info(textpage, char_idx)
            if not font_name and cp in (0x09, 0x0A, 0x0D):
                continue
            if cp == 0 or _is_legacy_symbol_font(font_name):
                c = ""
            glyphs.append({
                "char": c,
                "font": font_name,
                "size": round(size, 3),
                "flags": flags,
                "bbox": [round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)],
                "is_rule": False,
            })
    finally:
        close_pdfium_child(textpage)

    rules: List[Dict[str, Any]] = []
    strokes: List[Tuple[float, float, float, float]] = []
    other_paths: List[Tuple[float, float, float, float]] = []
    _collect_paths_from_container(page, False, pw, ph, rules, strokes, other_paths, blocked=blocked, images=images)
    covered_radicals = _recover_vector_radicals(glyphs, rules, strokes)

    def _inside_any(box: Tuple[float, float, float, float], regions: Sequence[Tuple[float, float, float, float]]) -> bool:
        for rx0, ry0, rx1, ry1 in regions:
            if box[0] >= rx0 and box[1] >= ry0 and box[2] <= rx1 and box[3] <= ry1:
                return True
        return False

    unhandled_paths = [p for p in other_paths if not _inside_any(p, covered_radicals)]
    return glyphs, rules, unhandled_paths


def extract_page_primitives(page: pdfium.PdfPage) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Extract all glyphs and thin horizontal vector rules from a PDFium page (top-left pt coords)."""
    glyphs, rules, _ = _extract_page_primitives_full(page)
    return glyphs, rules


def _has_unhandled_vector_path(
    unhandled_paths: Sequence[Tuple[float, float, float, float]],
    bbox_pt: Tuple[float, float, float, float],
    pad: float = 1.5,
) -> bool:
    """Return True if a visible non-rule, non-radical vector path lies inside the formula region."""
    x0, y0, x1, y1 = bbox_pt[0] - pad, bbox_pt[1] - pad, bbox_pt[2] + pad, bbox_pt[3] + pad
    for px0, py0, px1, py1 in unhandled_paths:
        cx = (px0 + px1) * 0.5
        cy = (py0 + py1) * 0.5
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            return True
    return False


def render_glyph_bitmaps(page: pdfium.PdfPage, nodes: Sequence[Dict[str, Any]], bmp_size: int = 24) -> np.ndarray:
    """Render area-averaged [N, bmp_size, bmp_size] uint8 ink bitmaps via PDFium."""
    n = len(nodes)
    out = np.zeros((n, bmp_size, bmp_size), dtype=np.uint8)
    glyph_sizes = [nd["size"] for nd in nodes if not nd.get("is_rule") and nd.get("size", 0) > 0]
    if not glyph_sizes:
        return out
    pw, ph = page.get_size()
    em = float(np.median(glyph_sizes))
    scale = min(48.0 / max(em, 4.0), 8.0)

    xs0 = [nd["bbox"][0] for nd in nodes]
    ys0 = [nd["bbox"][1] for nd in nodes]
    xs1 = [nd["bbox"][2] for nd in nodes]
    ys1 = [nd["bbox"][3] for nd in nodes]

    cx0 = max(0.0, min(xs0) - 2.0)
    cy0 = max(0.0, min(ys0) - 2.0)
    cx1 = min(pw, max(xs1) + 2.0)
    cy1 = min(ph, max(ys1) + 2.0)

    max_dim = max((cx1 - cx0) * scale, (cy1 - cy0) * scale, 1.0)
    if max_dim > 4096.0:
        scale *= 4096.0 / max_dim

    crop_left = cx0
    crop_right = max(0.0, pw - cx1)
    crop_top = cy0
    crop_bottom = max(0.0, ph - cy1)

    bitmap = page.render(scale=scale, crop=(crop_left, crop_bottom, crop_right, crop_top), grayscale=True)
    try:
        gray = bitmap.to_numpy()
    finally:
        close_pdfium_child(bitmap)
    if gray.ndim == 3:
        gray = gray[:, :, 0]
    ink = (255 - gray).astype(np.uint8)
    bh, bw = ink.shape

    for i, nd in enumerate(nodes):
        if nd.get("is_rule"):
            continue
        x0, y0, x1, y1 = nd["bbox"]
        rx0 = max(0.0, (x0 - cx0) * scale)
        ry0 = max(0.0, (y0 - cy0) * scale)
        rx1 = min(float(bw), (x1 - cx0) * scale)
        ry1 = min(float(bh), (y1 - cy0) * scale)
        rw, rh = rx1 - rx0, ry1 - ry0
        if rw < 0.5 or rh < 0.5:
            continue
        ix0, iy0 = int(math.floor(rx0)), int(math.floor(ry0))
        ix1, iy1 = min(bw, int(math.ceil(rx1))), min(bh, int(math.ceil(ry1)))
        patch = ink[iy0:iy1, ix0:ix1]
        if patch.size == 0:
            continue
        f = bmp_size / max(rw, rh)
        tw = max(1, min(bmp_size, int(round(rw * f))))
        th = max(1, min(bmp_size, int(round(rh * f))))
        interp = cv2.INTER_AREA if (patch.shape[1] >= tw and patch.shape[0] >= th) else cv2.INTER_LINEAR
        resized = cv2.resize(patch, (tw, th), interpolation=interp)
        off_x = (bmp_size - tw) // 2
        off_y = (bmp_size - th) // 2
        out[i, off_y:off_y + th, off_x:off_x + tw] = resized
    return out


def extract_region_nodes(
    page: pdfium.PdfPage,
    glyphs: Sequence[Dict[str, Any]],
    rules: Sequence[Dict[str, Any]],
    bbox_pt: Tuple[float, float, float, float],
    pad: float = 1.5,
    bmp_size: int = 24,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """Filter glyphs & rules whose centers lie inside bbox_pt and render 24x24 PDFium bitmaps."""
    x0, y0, x1, y1 = bbox_pt[0] - pad, bbox_pt[1] - pad, bbox_pt[2] + pad, bbox_pt[3] + pad

    def inside(b: Sequence[float]) -> bool:
        cx = (b[0] + b[2]) * 0.5
        cy = (b[1] + b[3]) * 0.5
        return x0 <= cx <= x1 and y0 <= cy <= y1

    nodes = [dict(g) for g in glyphs if inside(g["bbox"])]
    nodes.extend(dict(r) for r in rules if inside(r["bbox"]))
    nodes.sort(key=lambda t: (round(t["bbox"][0], 1), round(t["bbox"][1], 1)))

    # Some PDFs paint the same glyph twice at identical coordinates.
    seen = {}
    unique = []
    for nd in nodes:
        c = nd["char"]
        if c and not nd["is_rule"]:
            key = (c, nd["font"], tuple(nd["bbox"]))
            if key in seen:
                # PDFium can expand a ligature into two letters with one box.
                # An "ff" ligature is indistinguishable from two paints of f.
                if c == "f":
                    seen[key]["ambiguous_ligature"] = True
                continue
            seen[key] = nd
        nd["is_cjk"] = (not nd["is_rule"]) and is_cjk_char(c)
        nd["is_missing"] = (not nd["is_rule"]) and is_missing_char(c)
        unique.append(nd)

    bmps = render_glyph_bitmaps(page, unique, bmp_size=bmp_size)
    return unique, bmps


# ---------------------------------------------------------------------------
# Feature builder
# ---------------------------------------------------------------------------

def _font_flags_from_meta(font_name: str, pdf_flags: int, is_rule: bool, is_cjk: bool) -> np.ndarray:
    f = (font_name or "").lower()
    if "+" in f:
        f = f.split("+", 1)[1]
    out = np.zeros(14, dtype=np.float32)
    out[0] = 1.0 if (pdf_flags & 2) or any(k in f for k in ("ital", "mi", "sl", "obliq")) else 0.0
    out[1] = 1.0 if (pdf_flags & 16) or any(k in f for k in ("bold", "bx", "mb", "bf", "heavy")) else 0.0
    out[2] = 1.0 if any(k in f for k in ("cal", "cmsy", "script", "scr", "rsf", "eusb")) else 0.0
    out[3] = 1.0 if any(k in f for k in ("msbm", "bb", "doublestruck", "blackboard")) else 0.0
    out[4] = 1.0 if any(k in f for k in ("frak", "eufm")) else 0.0
    out[5] = 1.0 if any(k in f for k in ("sans", "sf", "cmss", "helv", "arial", "simhei")) else 0.0
    out[6] = 1.0 if (pdf_flags & 1) or any(k in f for k in ("mono", "tt", "cmtt", "cour")) else 0.0
    out[7] = 1.0 if any(k in f for k in ("sym", "cmsy", "msam", "msbm", "mtsyn")) else 0.0
    out[8] = 1.0 if any(k in f for k in ("ex", "cmex", "mtex", "blex")) else 0.0
    out[9] = 1.0 if any(k in f for k in ("cmmi", "mtmi", "math", "cambria", "stix")) else 0.0
    out[10] = 1.0 if any(k in f for k in ("cmr", "rm", "roman", "times", "palatino", "serif", "simsun")) else 0.0
    out[11] = 1.0 if any(d in f for d in ("5", "6", "7", "8")) else 0.0
    out[12] = 1.0 if is_rule else 0.0
    out[13] = 1.0 if is_cjk else 0.0
    return out


def _char_to_id(ch: str, is_rule: bool, vocab: Dict[str, int], n_char_vocab: int = 512) -> int:
    if is_rule:
        return CHAR_RULE
    if is_missing_char(ch):
        return CHAR_MISSING
    if is_cjk_char(ch):
        return CHAR_CJK
    if ch in vocab:
        return vocab[ch]
    bucket_base = max(CHAR_BASE + len(vocab), n_char_vocab - 128)
    n_buckets = max(1, n_char_vocab - bucket_base)
    return bucket_base + (zlib.crc32(ch.encode("utf-8")) % n_buckets)


def _slog1p(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def build_sequence_tensors(
    nodes: Sequence[Dict[str, Any]],
    bmps: np.ndarray,
    vocab: Dict[str, int],
    n_slots: int = 12,
    n_char_vocab: int = 512,
) -> Dict[str, np.ndarray]:
    n = len(nodes)
    L = 1 + n_slots + n
    bmp_size = bmps.shape[1] if bmps.ndim == 3 else 24

    char_ids = np.zeros(L, dtype=np.int64)
    char_ids[0] = CHAR_ROOT
    char_ids[1:1 + n_slots] = CHAR_SLOT

    node_feats = np.zeros((L, 28), dtype=np.float32)
    glyph_bmps = np.zeros((L, bmp_size, bmp_size), dtype=np.float32)
    boxes = np.zeros((L, 4), dtype=np.float32)
    sizes = np.ones(L, dtype=np.float32)

    if n == 0:
        return {
            "char_ids": char_ids,
            "node_feats": node_feats,
            "glyph_bmps": glyph_bmps,
            "pair_feats": np.zeros((L, L, 16), dtype=np.float32),
            "valid_mask": np.ones(L, dtype=bool),
        }

    glyph_sizes = [float(nd.get("size", 10.0)) for nd in nodes if not nd.get("is_rule") and nd.get("size", 0) > 0]
    em = max(float(np.median(glyph_sizes)) if glyph_sizes else 10.0, 2.0)

    raw_boxes = np.array([nd["bbox"] for nd in nodes], dtype=np.float32)
    eq_x0, eq_y0 = float(raw_boxes[:, 0].min()), float(raw_boxes[:, 1].min())
    eq_x1, eq_y1 = float(raw_boxes[:, 2].max()), float(raw_boxes[:, 3].max())
    cy_med = float(np.median((raw_boxes[:, 1] + raw_boxes[:, 3]) * 0.5))
    eq_w = max((eq_x1 - eq_x0) / em, 1e-3)
    eq_h = max((eq_y1 - eq_y0) / em, 1e-3)

    boxes[0] = np.array([0.0, (eq_y0 - cy_med) / em, eq_w, (eq_y1 - cy_med) / em], dtype=np.float32)
    sizes[0] = 1.0

    order_x = np.argsort(raw_boxes[:, 0], kind="stable")
    ranks = np.empty(n, dtype=np.float32)
    ranks[order_x] = np.arange(n, dtype=np.float32) / max(n - 1, 1)

    for i, nd in enumerate(nodes):
        pos = 1 + n_slots + i
        is_rule = bool(nd.get("is_rule", False))
        ch = nd.get("char", "")
        is_cjk = (not is_rule) and is_cjk_char(ch)
        char_ids[pos] = _char_to_id(ch, is_rule, vocab, n_char_vocab)

        ff = _font_flags_from_meta(nd.get("font", ""), int(nd.get("flags", 0)), is_rule, is_cjk)
        x0 = (nd["bbox"][0] - eq_x0) / em
        y0 = (nd["bbox"][1] - cy_med) / em
        x1 = (nd["bbox"][2] - eq_x0) / em
        y1 = (nd["bbox"][3] - cy_med) / em
        w = max(x1 - x0, 1e-3)
        h = max(y1 - y0, 1e-3)
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        sz = max(float(nd.get("size", em)) / em, 1e-2)

        boxes[pos] = np.array([x0, y0, x1, y1], dtype=np.float32)
        sizes[pos] = sz

        node_feats[pos, :14] = ff
        node_feats[pos, 14:] = np.array([
            x0 * 0.1, y0 * 0.1, x1 * 0.1, y1 * 0.1,
            math.log(w), math.log(h),
            cx * 0.1, cy * 0.1,
            math.log(sz),
            1.0 if is_rule else 0.0,
            math.log(w / h),
            ranks[i],
            cx / eq_w,
            (cy - boxes[0, 1]) / eq_h,
        ], dtype=np.float32)
        if not is_rule and i < len(bmps):
            glyph_bmps[pos] = bmps[i].astype(np.float32) / 255.0

    x0 = boxes[:, 0]
    y0 = boxes[:, 1]
    x1 = boxes[:, 2]
    y1 = boxes[:, 3]
    w = np.maximum(x1 - x0, 1e-3)
    h = np.maximum(y1 - y0, 1e-3)
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5

    inter_x = np.maximum(0.0, np.minimum(x1[:, None], x1[None, :]) - np.maximum(x0[:, None], x0[None, :]))
    inter_y = np.maximum(0.0, np.minimum(y1[:, None], y1[None, :]) - np.maximum(y0[:, None], y0[None, :]))

    pair = np.zeros((L, L, 16), dtype=np.float32)
    pair[:, :, 0] = _slog1p(cx[:, None] - cx[None, :])
    pair[:, :, 1] = _slog1p(cy[:, None] - cy[None, :])
    pair[:, :, 2] = _slog1p(x0[:, None] - x1[None, :])
    pair[:, :, 3] = _slog1p(x0[None, :] - x1[:, None])
    pair[:, :, 4] = _slog1p(y0[:, None] - y1[None, :])
    pair[:, :, 5] = _slog1p(y0[None, :] - y1[:, None])
    pair[:, :, 6] = _slog1p(y0[:, None] - y0[None, :])
    pair[:, :, 7] = _slog1p(y1[:, None] - y1[None, :])
    pair[:, :, 8] = inter_x / np.minimum(w[:, None], w[None, :])
    pair[:, :, 9] = inter_y / np.minimum(h[:, None], h[None, :])
    pair[:, :, 10] = np.log(sizes[:, None] / sizes[None, :])
    pair[:, :, 11] = np.log(h[:, None] / h[None, :])

    is_slot = np.zeros(L, dtype=bool)
    is_slot[1:1 + n_slots] = True
    slot_pair = is_slot[:, None] | is_slot[None, :]
    pair[slot_pair, :12] = 0.0

    pair[0, :, 12] = 1.0
    pair[:, 0, 13] = 1.0
    pair[1:1 + n_slots, :, 14] = 1.0
    pair[:, 1:1 + n_slots, 15] = 1.0

    return {
        "char_ids": char_ids,
        "node_feats": node_feats,
        "glyph_bmps": glyph_bmps,
        "pair_feats": pair,
        "valid_mask": np.ones(L, dtype=bool),
    }


# ---------------------------------------------------------------------------
# Constrained Chu-Liu-Edmonds MST decoder
# ---------------------------------------------------------------------------

def _log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return (x - m) - np.log(np.sum(e, axis=axis, keepdims=True) + 1e-12)


def chu_liu_edmonds(scores: np.ndarray) -> np.ndarray:
    n = scores.shape[0]
    if n <= 1:
        return np.array([-1] * n, dtype=np.int64)

    sc = scores.copy()
    np.fill_diagonal(sc, -1e9)
    sc[0, :] = -1e9
    parents = np.argmax(sc, axis=1)
    parents[0] = -1

    visited = np.zeros(n, dtype=np.int8)
    cycle_nodes: Optional[List[int]] = None
    for start in range(1, n):
        if visited[start] != 0:
            continue
        path_idx: Dict[int, int] = {}
        path: List[int] = []
        cur = start
        while cur != 0 and visited[cur] == 0:
            if cur in path_idx:
                cycle_nodes = path[path_idx[cur]:]
                break
            path_idx[cur] = len(path)
            path.append(cur)
            cur = int(parents[cur])
        for v in path:
            visited[v] = 1
        if cycle_nodes is not None:
            break

    if cycle_nodes is None:
        return parents

    in_cycle = np.zeros(n, dtype=bool)
    in_cycle[cycle_nodes] = True
    cycle_id = 1
    old_to_new = np.full(n, -1, dtype=np.int64)
    old_to_new[0] = 0
    new_to_old: List[int] = [0, -1]
    nxt = 2
    for i in range(1, n):
        if in_cycle[i]:
            old_to_new[i] = cycle_id
        else:
            old_to_new[i] = nxt
            new_to_old.append(i)
            nxt += 1

    m = nxt
    contracted = np.full((m, m), -1e9, dtype=np.float64)
    best_in_node = np.full(m, -1, dtype=np.int64)
    best_out_parent = np.full(m, -1, dtype=np.int64)
    cycle_weight_sum = sum(sc[v, parents[v]] for v in cycle_nodes)

    for v in range(1, n):
        nv = old_to_new[v]
        for u in range(n):
            nu = old_to_new[u]
            if nv == nu:
                continue
            if not in_cycle[v] and not in_cycle[u]:
                contracted[nv, nu] = sc[v, u]
            elif in_cycle[v] and not in_cycle[u]:
                w = sc[v, u] - sc[v, parents[v]] + cycle_weight_sum
                if w > contracted[cycle_id, nu]:
                    contracted[cycle_id, nu] = w
                    best_in_node[nu] = v
            elif not in_cycle[v] and in_cycle[u]:
                if sc[v, u] > contracted[nv, cycle_id]:
                    contracted[nv, cycle_id] = sc[v, u]
                    best_out_parent[nv] = u

    c_parents = chu_liu_edmonds(contracted)

    res = parents.copy()
    enter_parent_new = int(c_parents[cycle_id])
    enter_parent_old = new_to_old[enter_parent_new]
    kick_node = int(best_in_node[enter_parent_new])
    res[kick_node] = enter_parent_old

    for nv in range(2, m):
        v_old = new_to_old[nv]
        pu_new = int(c_parents[nv])
        if pu_new == cycle_id:
            res[v_old] = int(best_out_parent[nv])
        else:
            res[v_old] = new_to_old[pu_new]
    res[0] = -1
    return res


def decode_tree_with_confidence(
    arc_logits: np.ndarray,
    rel_logits: np.ndarray,
    active_indices: Sequence[int],
    constrained: bool = True,
) -> Tuple[Dict[int, int], Dict[int, int], float, float]:
    order = [0] + [i for i in active_indices if i != 0]
    m = len(order)
    sub_arc = arc_logits[np.ix_(order, order)].astype(np.float64)
    log_p_arc = _log_softmax(sub_arc, axis=-1)
    tree_sub = chu_liu_edmonds(log_p_arc)

    sub_rel = rel_logits[np.ix_(order, order)].astype(np.float64)
    log_p_rel = _log_softmax(sub_rel, axis=-1)

    rel_sub = np.zeros(m, dtype=np.int64)
    for k in range(1, m):
        rel_sub[k] = int(np.argmax(log_p_rel[k, int(tree_sub[k])]))

    if constrained and m > 2:
        repeatable = {REL2ID["extend"]}
        grid_rels = {REL2ID["cellr"], REL2ID["celld"]}
        root_rel = REL2ID["root"]

        def _is_ancestor(u: int, v: int) -> bool:
            cur = v
            steps = 0
            while cur > 0 and steps < m:
                if cur == u:
                    return True
                cur = int(tree_sub[cur])
                steps += 1
            return False

        for _ in range(3):
            slots_used: Dict[Tuple[int, int], List[int]] = {}
            for k in range(1, m):
                p = int(tree_sub[k])
                r = int(rel_sub[k])
                if r in repeatable:
                    continue
                slots_used.setdefault((p, r), []).append(k)

            moved_any = False
            for (p, r), kids in list(slots_used.items()):
                if len(kids) <= 1:
                    continue
                kids.sort(key=lambda c: float(log_p_arc[c, p] + log_p_rel[c, p, r]), reverse=True)
                for loser in kids[1:]:
                    joint = log_p_arc[loser, :, None] + log_p_rel[loser, :, :]
                    flat_order = np.argsort(-joint.ravel())
                    n_rels = joint.shape[1]
                    for flat_idx in flat_order[:40]:
                        cand_p = int(flat_idx // n_rels)
                        cand_r = int(flat_idx % n_rels)
                        if cand_p == loser:
                            continue
                        if cand_p == 0 and cand_r != root_rel:
                            continue
                        if cand_p != 0 and cand_r == root_rel:
                            continue
                        if cand_r in grid_rels and float(np.exp(log_p_rel[loser, cand_p, cand_r])) < 0.30:
                            continue
                        if cand_r not in repeatable and (cand_p, cand_r) in slots_used:
                            continue
                        if _is_ancestor(loser, cand_p):
                            continue
                        tree_sub[loser] = cand_p
                        rel_sub[loser] = cand_r
                        slots_used.setdefault((cand_p, cand_r), []).append(loser)
                        moved_any = True
                        break
            if not moved_any:
                break

    parents: Dict[int, int] = {}
    rels: Dict[int, int] = {}
    edge_probs: List[float] = []
    for k in range(1, m):
        child_orig = order[k]
        p_sub = int(tree_sub[k])
        parent_orig = order[p_sub]
        r_id = int(rel_sub[k])
        parents[child_orig] = parent_orig
        rels[child_orig] = r_id
        edge_probs.append(float(np.exp(log_p_arc[k, p_sub] + log_p_rel[k, p_sub, r_id])))

    if not edge_probs:
        return parents, rels, 0.0, 0.0
    return parents, rels, float(min(edge_probs)), float(np.mean(edge_probs))


# ---------------------------------------------------------------------------
# Deterministic tree-to-LaTeX writer
# ---------------------------------------------------------------------------

def _escape_text_char(ch: str) -> str:
    return TEX_SPECIAL_TEXT.get(ch, ch)


def _node_symbol(nd: Dict[str, Any]) -> str:
    sym = nd.get("latex_sym", "<PASSTHROUGH>")
    ch = nd.get("char", "")
    if sym and sym != "<PASSTHROUGH>":
        return MATH_SPECIAL_ESCAPE.get(sym, sym)
    if ch and 0x1D400 <= ord(ch[0]) <= 0x1D7FF:
        ch = unicodedata.normalize("NFKD", ch)
    if ch in UNICODE_TO_LATEX:
        return UNICODE_TO_LATEX[ch]
    if ch and not is_missing_char(ch):
        if ch in "{}":
            return "\\" + ch
        if ch in MATH_SPECIAL_ESCAPE:
            return MATH_SPECIAL_ESCAPE[ch]
        return ch
    return ""


def _wrap_font(tok: str, font_cmd: str) -> str:
    if not font_cmd or not tok:
        return tok
    return rf"\{font_cmd}{{{tok}}}"


def _balance_delimiters(latex: str) -> str:
    """Ensure \\left/\\right pairs are balanced within every grid cell/row so MathJax/KaTeX never fails."""
    tokens = latex.split()
    left_skip = (r"\leftarrow", r"\Leftarrow", r"\leftrightarrow", r"\Leftrightarrow")
    right_skip = (r"\rightarrow", r"\Rightarrow")
    stack: List[int] = []
    unmatched: set[int] = set()
    for i, t in enumerate(tokens):
        # \left/\right cannot cross alignment tabs (&), line breaks (\\), or \begin/\end boundaries.
        if t in ("&", r"\\") or t.startswith((r"\begin{", r"\end{")):
            unmatched.update(stack)
            stack.clear()
        elif t.startswith(r"\left") and t not in left_skip:
            stack.append(i)
        elif t.startswith(r"\right") and t not in right_skip:
            if stack:
                stack.pop()
            else:
                unmatched.add(i)
    unmatched.update(stack)
    if not unmatched:
        return latex
    for i in unmatched:
        t = tokens[i]
        if t.startswith(r"\left"):
            d = t[5:]
            tokens[i] = "" if d == "." else d
        elif t.startswith(r"\right"):
            d = t[6:]
            tokens[i] = "" if d == "." else d
    return " ".join(t for t in tokens if t)


_ASCII_RUN_RE = re.compile(r"((?:\\(?:mathrm|text)\{[A-Za-z0-9]+\})(?:\s+\\(?:mathrm|text)\{[A-Za-z0-9]+\})+)")
_ASCII_PIECE_RE = re.compile(r"\\(?:mathrm|text)\{([A-Za-z0-9]+)\}")
_FONT_RUN_RES = {
    cmd: (
        re.compile(rf"(\\{cmd}\{{[A-Za-z0-9]+\}}(?:\s+\\{cmd}\{{[A-Za-z0-9]+\}})+)"),
        re.compile(rf"\\{cmd}\{{([A-Za-z0-9]+)\}}"),
    )
    for cmd in ("mathrm", "mathbf", "mathsf", "mathtt", "mathit")
}
_NAMED_OP_RE = re.compile(
    r"\\(?:mathrm|text)\{(" + "|".join(sorted(NAMED_OPS, key=len, reverse=True)) + r")\}"
)


def _cleanup_latex(latex: str) -> str:
    def _merge_ascii_run(m: re.Match) -> str:
        inner = "".join(_ASCII_PIECE_RE.findall(m.group(1)))
        if inner in NAMED_OPS:
            return "\\" + inner
        return rf"\mathrm{{{inner}}}"

    latex = _ASCII_RUN_RE.sub(_merge_ascii_run, latex)

    for cmd, (run_pat, piece_pat) in _FONT_RUN_RES.items():
        def _repl(m: re.Match, _cmd: str = cmd, _piece: re.Pattern = piece_pat) -> str:
            inner = "".join(_piece.findall(m.group(1)))
            if _cmd == "mathrm" and inner in NAMED_OPS:
                return "\\" + inner
            return rf"\{_cmd}{{{inner}}}"

        latex = run_pat.sub(_repl, latex)

    latex = _NAMED_OP_RE.sub(lambda m: "\\" + m.group(1), latex)
    latex = latex.replace(r"\text{-}", "-")
    return latex


def tree_to_latex(
    nodes: Sequence[Dict[str, Any]],
    parents: Sequence[int],
    relations: Sequence[str],
    display: bool = True,
) -> Tuple[str, Dict[str, Any]]:
    del display  # Reserved for future display/inline formatting differences.
    n = len(nodes)
    if n == 0:
        return "", {"visited": 0, "total": 0, "unvisited_count": 0, "ok": False, "reason": "empty"}

    children: Dict[int, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
    roots: List[int] = []
    for i in range(n):
        p = parents[i]
        r = relations[i]
        if p < 0 or r == "root":
            roots.append(i)
        else:
            children[p][r].append(i)

    for p in children:
        for r in children[p]:
            children[p][r].sort(key=lambda idx: (nodes[idx]["bbox"][0], nodes[idx]["bbox"][1]))
    roots.sort(key=lambda idx: (nodes[idx]["bbox"][0], nodes[idx]["bbox"][1]))

    visited: set[int] = set()

    def mark_extends(idx: int) -> None:
        for e in children[idx].get("extend", []):
            visited.add(e)
            mark_extends(e)

    def _has_structural_children(idx: int) -> bool:
        c = children[idx]
        return any(
            c.get(k)
            for k in ("sub", "sup", "above", "below", "num", "den", "radicand", "accentee", "cellr", "celld")
        )

    def _attach_scripts(idx: int, base: str) -> str:
        c = children[idx]
        sub_nodes = c.get("sub", []) or c.get("below", [])
        sup_nodes = c.get("sup", []) or c.get("above", [])
        use_limits = bool(c.get("below") or c.get("above")) and nodes[idx].get("kind") == "op"
        out = base
        if sup_nodes and out.endswith(r"^{\circ}"):
            out = "{" + out + "}"
        if use_limits:
            out += r"\limits"
        if sub_nodes:
            sub_s = emit_chain(sub_nodes[0])
            if sub_s:
                out += f"_{{{sub_s}}}"
        if sup_nodes:
            sup_s = emit_chain(sup_nodes[0])
            if sup_s:
                out += f"^{{{sup_s}}}"
        return out

    def _should_override_text_node(nd: Dict[str, Any]) -> bool:
        if nd.get("kind") != "text":
            return False
        sym = nd.get("latex_sym", "<PASSTHROUGH>")
        if not sym or sym == "<PASSTHROUGH>":
            return False
        ch = nd.get("char", "")
        return is_missing_char(ch) or (
            sym != ch and not is_cjk_char(ch) and (not ch.isascii() or sym.startswith("\\"))
        )

    def emit_chain(start_idx: int) -> str:
        parts: List[str] = []
        cur: Optional[int] = start_idx
        while cur is not None and cur not in visited:
            nd = nodes[cur]
            kind = nd.get("kind", "char")

            if kind in ("text", "cjk") and not _has_structural_children(cur) and not _should_override_text_node(nd):
                run_chars: List[str] = []
                last_node = cur
                prev_box = None
                nxt: Optional[int] = cur
                while nxt is not None and nxt not in visited:
                    n_nd = nodes[nxt]
                    if n_nd.get("kind") not in ("text", "cjk") or _should_override_text_node(n_nd):
                        break
                    if nxt != cur and _has_structural_children(nxt):
                        break
                    visited.add(nxt)
                    mark_extends(nxt)
                    ch = n_nd.get("char", "")
                    if not is_missing_char(ch):
                        nb = n_nd.get("bbox")
                        if prev_box is not None and nb is not None:
                            gap = nb[0] - prev_box[2]
                            em_est = max(float(n_nd.get("size", 10.0)), 4.0)
                            if gap > 0.22 * em_est:
                                run_chars.append(" ")
                        run_chars.append(_escape_text_char(ch))
                        prev_box = nb
                    last_node = nxt
                    rights = children[nxt].get("right", [])
                    nxt = rights[0] if rights else None
                txt = "".join(run_chars)
                seg = rf"\text{{{txt}}}" if txt else ""
                seg = _attach_scripts(last_node, seg)
                if seg:
                    parts.append(seg)
                cur = nxt
                continue

            visited.add(cur)
            mark_extends(cur)
            seg = emit_single(cur)
            if seg:
                parts.append(seg)
            rights = children[cur].get("right", [])
            afters = children[cur].get("after", [])
            if rights:
                cur = rights[0]
            elif afters:
                cur = afters[0]
            else:
                cur = None
        return " ".join(p for p in parts if p)

    def emit_grid(head_idx: int) -> str:
        env = nodes[head_idx].get("env") or "aligned"
        rows: List[List[str]] = []
        row_head: Optional[int] = head_idx
        while row_head is not None:
            row_cells: List[str] = []
            cell: Optional[int] = row_head
            while cell is not None:
                visited.add(cell)
                mark_extends(cell)
                cell_seg = emit_single(cell, ignore_grid=True)
                rights = children[cell].get("right", [])
                if rights:
                    tail = emit_chain(rights[0])
                    cell_seg = f"{cell_seg} {tail}".strip()
                row_cells.append(cell_seg)
                cellrs = children[cell].get("cellr", [])
                cell = cellrs[0] if (cellrs and cellrs[0] not in visited) else None
            rows.append(row_cells)
            cellds = children[row_head].get("celld", [])
            row_head = cellds[0] if (cellds and cellds[0] not in visited) else None

        if env in ("aligned", "gathered") and len(rows) == 1:
            return " ".join(cell for cell in rows[0] if cell)

        body = r" \\ ".join(" & ".join(r) for r in rows)
        if env == "substack":
            return rf"\substack{{{body}}}"
        if env == "array":
            n_cols = max((len(r) for r in rows), default=1)
            return rf"\begin{{array}}{{{'c' * n_cols}}} {body} \end{{array}}"
        return rf"\begin{{{env}}} {body} \end{{{env}}}"

    def emit_single(idx: int, ignore_grid: bool = False) -> str:
        nd = nodes[idx]
        c = children[idx]
        kind = nd.get("kind", "char")

        if not ignore_grid and (c.get("cellr") or c.get("celld")):
            return emit_grid(idx)

        if kind == "bar":
            num_s = emit_chain(c["num"][0]) if c.get("num") else ""
            den_s = emit_chain(c["den"][0]) if c.get("den") else ""
            return _attach_scripts(idx, rf"\frac{{{num_s}}}{{{den_s}}}")

        if kind == "atop":
            num_s = emit_chain(c["num"][0]) if c.get("num") else ""
            den_s = emit_chain(c["den"][0]) if c.get("den") else ""
            lf = _node_symbol(nodes[c["lfence"][0]]) if c.get("lfence") else ""
            rf = _node_symbol(nodes[c["rfence"][0]]) if c.get("rfence") else ""
            for k in ("lfence", "rfence"):
                for fn in c.get(k, []):
                    visited.add(fn)
                    mark_extends(fn)
            if lf == "(" and rf == ")":
                return _attach_scripts(idx, rf"\binom{{{num_s}}}{{{den_s}}}")
            return _attach_scripts(idx, rf"\genfrac{{{lf}}}{{{rf}}}{{0pt}}{{}}{{{num_s}}}{{{den_s}}}")

        if kind == "rad":
            rad_s = emit_chain(c["radicand"][0]) if c.get("radicand") else ""
            if c.get("index"):
                deg_s = emit_chain(c["index"][0])
                return _attach_scripts(idx, rf"\sqrt[{deg_s}]{{{rad_s}}}")
            return _attach_scripts(idx, rf"\sqrt{{{rad_s}}}")

        if kind == "over":
            base_s = emit_chain(c["overbase"][0]) if c.get("overbase") else ""
            return _attach_scripts(idx, rf"\overline{{{base_s}}}")

        if kind == "under":
            base_s = emit_chain(c["underbase"][0]) if c.get("underbase") else ""
            return _attach_scripts(idx, rf"\underline{{{base_s}}}")

        if kind == "brace_over":
            base_s = emit_chain(c["overbase"][0]) if c.get("overbase") else ""
            return _attach_scripts(idx, rf"\overbrace{{{base_s}}}")

        if kind == "brace_under":
            base_s = emit_chain(c["underbase"][0]) if c.get("underbase") else ""
            return _attach_scripts(idx, rf"\underbrace{{{base_s}}}")

        if kind in ("accent", "botaccent"):
            cmd = nd.get("latex_sym", "")
            if not cmd or cmd == "<PASSTHROUGH>" or not cmd.startswith("\\"):
                cmd = ACCENT_CMDS.get(cmd, "") or ACCENT_CMDS.get(nd.get("char", ""), r"\hat")
            base_s = emit_chain(c["accentee"][0]) if c.get("accentee") else ""
            if not base_s:
                return _attach_scripts(idx, "")
            return _attach_scripts(idx, rf"{cmd}{{{base_s}}}")

        if kind in ("fence_l", "fence_m", "fence_r"):
            sym = _node_symbol(nd) or "."
            if sym not in VALID_DELIMITERS:
                return _attach_scripts(idx, "" if sym == "." else sym)
            if kind == "fence_l":
                return _attach_scripts(idx, rf"\left{sym}")
            if kind == "fence_m":
                return _attach_scripts(idx, rf"\middle{sym}")
            return _attach_scripts(idx, rf"\right{sym}")

        if kind == "empty":
            # Avoid wrapping an entire standalone root or script expression as {}^{expr} or {}_{expr}.
            is_standalone = (parents[idx] < 0 and len(roots) == 1) or relations[idx] in ("sub", "sup", "below", "above")
            if is_standalone and not c.get("right") and not c.get("after"):
                sub_nodes = c.get("sub", []) or c.get("below", [])
                sup_nodes = c.get("sup", []) or c.get("above", [])
                if bool(sub_nodes) != bool(sup_nodes):
                    return emit_chain((sub_nodes or sup_nodes)[0])
            return _attach_scripts(idx, "{}")

        if kind in ("text", "cjk"):
            if _should_override_text_node(nd):
                return _attach_scripts(idx, _node_symbol(nd))
            ch = nd.get("char", "")
            seg = rf"\text{{{_escape_text_char(ch)}}}" if (ch and not is_missing_char(ch)) else ""
            return _attach_scripts(idx, seg)

        tok = _node_symbol(nd)
        if tok in UNARY_MATH_CMDS:
            arg = ""
            if tok == r"\sqrt" and c.get("radicand"):
                arg = emit_chain(c["radicand"][0])
            elif c.get("accentee"):
                arg = emit_chain(c["accentee"][0])
            tok = rf"{tok}{{{arg}}}" if arg else ""
        tok = _wrap_font(tok, nd.get("font_cmd", ""))
        return _attach_scripts(idx, tok)

    out_parts = [emit_chain(r) for r in roots if r not in visited]
    latex = " ".join(p for p in out_parts if p).strip()
    latex = _balance_delimiters(latex)
    latex = _cleanup_latex(latex)

    unvisited = [i for i in range(n) if i not in visited]
    diag = {
        "visited": len(visited),
        "total": n,
        "unvisited_count": len(unvisited),
        "ok": len(unvisited) == 0 and bool(latex),
    }
    return latex, diag


# ---------------------------------------------------------------------------
# ONNX Runtime inference engine
# ---------------------------------------------------------------------------

# Compare emitted commands, not substrings (\int must not match \infty).
_OUTPUT_TOKEN = re.compile(
    r"\\(?:(?:left|right)\s*(?:[.|/<>]|\\(?:\||[lr]?[vV]ert|[lr](?:angle|floor|ceil)|backslash|uparrow|downarrow))"
    r"|[a-zA-Z]+|.)|[\[\](),_^]"
)
_MARK_ALIASES = {r"\widehat": r"\hat", r"\widetilde": r"\tilde"}
_INTEGRALS = {"∫": 1, "∬": 2, "∭": 3}
_FENCE_PAIRS = {("(", ")"), ("[", "]"), (r"\{", r"\}"),
                (r"\left\langle", r"\right\rangle"), (r"\left\langle", r"\right|"),
                (r"\left|", r"\right\rangle"), (r"\left|", r"\right|"),
                (r"\left\lfloor", r"\right\rfloor"), (r"\left\lceil", r"\right\rceil"),
                (r"\left<", r"\right>"), (r"\left/", r"\right/"),
                (r"\left\backslash", r"\right\backslash")}
_MARK_COMMANDS = {"under": r"\underline", "over": r"\overline", "rad": r"\sqrt",
                  "brace_over": r"\overbrace", "brace_under": r"\underbrace"}
_CHECK_SYMBOLS = frozenset("∫∬∭∮∑∏ℏ∇∪∩⇒⇔≠±×÷")


def _output_risk(latex, nodes, parents, relations, *, allow_fallback=True):
    stack = []
    delimiters = []
    unmatched = False
    counts = defaultdict(int)
    for token in _OUTPUT_TOKEN.findall(latex):
        # A sided bar can pair with an invisible delimiter or an angle bracket.
        sided = token.startswith((r"\left", r"\right")) and (
            token.endswith((".", "|", "/", "<", ">")) or "\\" in token[1:])
        if sided:
            token = "".join(token.split())
            if token.endswith(("|", "vert", "Vert")):
                token = r"\left|" if token.startswith(r"\left") else r"\right|"
        if sided or token in ("(", ")", "[", "]", r"\{", r"\}"):
            delimiters.append(token.lstrip("\\"))
        if token in ("(", "[", r"\{") or (sided and token.startswith(r"\left")):
            stack.append((token, False))
        elif token == "," and stack:
            stack[-1] = (stack[-1][0], True)
        elif token in (")", "]", r"\}") or (sided and token.startswith(r"\right")):
            if not stack:
                unmatched = True
                continue
            opening, comma = stack.pop()
            # Mixed delimiters are valid for half-open intervals.
            if (opening != r"\left." and token != r"\right."
                    and (opening, token) not in _FENCE_PAIRS
                    and not (comma and opening in ("(", "[") and token in (")", "]"))):
                return "unbalanced_delimiter"
        counts[_MARK_ALIASES.get(token, token)] += 1

    source_integrals = 0
    for node, parent, rel in zip(nodes, parents, relations):
        if rel == "extend":
            continue
        kind, ch = node["kind"], node["char"]
        expected = _MARK_COMMANDS.get(kind)
        if ch in _INTEGRALS:
            source_integrals += _INTEGRALS[ch]
        elif ch in _CHECK_SYMBOLS:
            expected = UNICODE_TO_LATEX[ch]
        elif ch in ("˙", "̇", "¨", "̈", "ˆ", "̂", "˜", "̃"):
            expected = ACCENT_CMDS[ch]
        if expected:
            counts[expected] -= 1
            if counts[expected] < 0:
                return "missing_symbol"
        # The writer unwraps standalone scripts on an empty virtual base.
        if rel in ("sup", "sub") and parent >= 0 and nodes[parent]["kind"] != "empty":
            key = "^" if rel == "sup" else "_"
            counts[key] -= 1
            if counts[key] < 0:
                return "missing_script"
    if source_integrals and source_integrals != counts[r"\int"] + 2 * counts[r"\iint"] + 3 * counts[r"\iiint"]:
        return "missing_symbol"
    if allow_fallback and (stack or unmatched):
        # A crop may contain only part of a line-wrapped formula. Never invent
        # a mate when the output reproduces the exact visible delimiter sequence.
        source = [n["char"] for n in nodes if n["char"] in ("(", ")", "[", "]", "{", "}")]
        # A truncated citation in a script is not a line-wrapped expression.
        if not source or source != delimiters or re.search(r"[_^]\{\s*\[[^\[\]{}]*\}", latex):
            return "unbalanced_delimiter"
    # Some fonts encode a negated membership sign as two overlaid glyphs.
    if allow_fallback and re.search(r"/\s*\\in(?![a-zA-Z])", latex):
        return "ambiguous_negation"
    if allow_fallback and re.search(r"(?:^| )a \\(?:sin|cos|tan) (?:\\left)?\(", latex):
        return "ambiguous_function"
    return ""


def _ragged_matrix(nodes, parents, relations):
    right, down = {}, {}
    for i, (parent, rel) in enumerate(zip(parents, relations)):
        if rel == "cellr":
            right[parent] = i
        elif rel == "celld":
            down[parent] = i
    for i, node in enumerate(nodes):
        if node["env"].endswith("matrix") or node["env"] == "array":
            widths = set()
            row = i
            while row is not None:
                col, width = row, 1
                while col in right:
                    col = right[col]
                    width += 1
                widths.add(width)
                row = down.get(row)
            if len(widths) > 1:
                return True
    return False


def _formula_risk(nodes, parents, relations, n_real, sym_logits, kind_logits, *, allow_fallback=True):
    """Mirror pdf_formula.rs. Reject suspect output without rewriting the math."""
    children = defaultdict(set)
    # A vertical stack without column or matrix evidence can be a fraction
    # whose rule was painted outside the PDF text layer.
    if "celld" in relations:
        if allow_fallback and "cellr" not in relations and all(node["env"] in ("", "aligned", "gathered") for node in nodes):
            return "ambiguous_stack"
        if allow_fallback and any(node["kind"] == "cjk" or _is_protected_cjk(node["char"]) for node in nodes):
            return "mixed_text_grid"
        if _ragged_matrix(nodes, parents, relations):
            return "ragged_matrix"
    for child, (parent, rel) in enumerate(zip(parents, relations)):
        if parent >= 0:
            children[parent].add(rel)
        if rel in ("sup", "sub") and 0 <= parent < n_real and child < n_real:
            base, script = nodes[parent], nodes[child]
            if base["kind"] in ("char", "text") and script["kind"] in ("char", "text"):
                if _node_symbol(base) in ("+", "-", "="):
                    return "operator_script"
                y, sy = base["bbox"], script["bbox"]
                if (rel == "sup" and sy[1] >= y[3]) or (rel == "sub" and sy[3] <= y[1]):
                    return "script_geometry"

    for i, node in enumerate(nodes):
        if relations[i] == "extend":
            continue  # An extension stroke has no radicand of its own.
        if node["kind"] in ("bar", "atop") and not {"num", "den"} <= children[i]:
            return "incomplete_fraction"
        if node["kind"] == "rad" and "radicand" not in children[i]:
            return "incomplete_radical"
        if ((node["kind"] in ("over", "brace_over") and "overbase" not in children[i])
                or (node["kind"] in ("under", "brace_under") and "underbase" not in children[i])
                or (node["kind"] in ("accent", "botaccent") and "accentee" not in children[i])):
            return "incomplete_accent"
        if i >= n_real or node.get("is_rule"):
            continue
        ch = node["char"]
        sym = node["latex_sym"]
        if ch == "∫" and _node_symbol(node) not in (r"\int", r"\iint", r"\iiint"):
            return "glyph_conflict"
        if ch in ("∑", "∏", "ℏ", "∇", "∪", "∩", "⇒", "⇔") and _node_symbol(node) != UNICODE_TO_LATEX[ch]:
            return "glyph_conflict"
        face = node["font"].split("+")[-1].upper()
        # AMS symbol fonts encode relations and arrows at ASCII positions.
        if ch in ("≳", "≲", "⩽", "⩾") and sym in ("&", "<", ">", "="):
            return "glyph_conflict"
        if len(sym) == 1 and sym.isascii() and (sym.isalpha() or sym in "<>") and face.startswith("MSAM"):
            return "glyph_conflict"
        if sym.isascii() and sym.isdigit() and (
            ch in ("⩽", "⩾", "≤", "≥", "≠", "\u0338", "∇", "±", "×", "÷")
            or face.startswith(("CMSY", "MSAM", "MSBM"))
        ):
            return "glyph_conflict"
        if (len(ch) == len(sym) == 1 and ch.isascii() and sym.isascii()
                and ch != sym and (ch.isalnum() or ch in "+-=()[]<>")
                and (sym.isalnum() or sym in "+-=()[]<>.,")):
            # Embedded AdvPS symbol fonts use ASCII letters for operators.
            if ch.isalpha() and sym in "+-=" and face.startswith("ADVPS"):
                continue
            return "glyph_conflict"

    # Only score actual glyphs. CJK characters are copied from the PDF.
    use = [i for i in range(n_real) if not nodes[i].get("is_rule")
           and not _is_protected_cjk(nodes[i]["char"]) and relations[i] != "extend"]
    if use:
        for is_kind, logits in ((False, sym_logits), (True, kind_logits)):
            rows = logits[use].astype(np.float64)
            if not np.isfinite(rows).all():
                return "invalid_logits"
            weights = np.exp(rows - rows.max(axis=1, keepdims=True))
            mass = weights.sum(axis=1)
            if allow_fallback:
                for row in np.flatnonzero(mass > 2.0):
                    node = nodes[use[row]]
                    ch = node["char"]
                    # Only pool char/text for a literal with identical spelling.
                    if (is_kind and node["kind"] in ("char", "text") and len(ch) == 1 and ch.isascii()
                            and (ch.isalnum() or ch in ",.;:") and _node_symbol(node) == ch
                            and weights[row, :2].min() > weights[row, 2:].max(initial=0)
                            and weights[row, :2].sum() * 2 >= mass[row]):
                        continue
                    return "ambiguous_glyph"
    return ""


class RapidFormulaPdfModel:
    """Self-contained RapidFormula-PDF ONNX inference engine for born-digital PDFs."""

    def __init__(
        self,
        model_dir_or_path: Union[str, Path, None] = None,
        engine_cfg: Optional[Dict[str, Any]] = None,
        min_conf: float = 0.15,
        max_nodes: int = 220,
    ):
        if model_dir_or_path is None:
            model_path = Path(ModelProcessor.get_model_path(ModelType.RAPID_FORMULA_PDF))
        else:
            model_path = Path(model_dir_or_path)

        if not model_path.is_file():
            raise FileNotFoundError(f"RapidFormula-PDF model not found: {model_path}")

        self.model_path = model_path
        self.min_conf = float(min_conf)
        self.max_nodes = int(max_nodes)

        runtime_cfg = engine_config("formula", engine_cfg)
        requested = requested_device(runtime_cfg)
        mode = auto_device() if requested == "auto" else requested
        # Keep dynamic-sequence non-autoregressive graph off DirectML/WebGPU.
        if mode.partition(":")[0] in ("dml", "directml", "webgpu"):
            requested = "cpu"

        self.session = create_model_session(model_path, cfg=runtime_cfg, device=requested)
        meta = self.session.get_modelmeta().custom_metadata_map
        if "config_json" not in meta or "vocab_json" not in meta:
            raise ValueError(f"Missing embedded config_json/vocab_json metadata in {model_path}")

        self.config: Dict[str, Any] = json.loads(meta["config_json"])
        self.vocab: Dict[str, int] = json.loads(meta["vocab_json"])
        self.n_slots = int(self.config.get("n_slots", 12))
        self.n_char_vocab = int(self.config.get("n_char_vocab", 512))
        self.bmp_size = int(self.config.get("bmp_size", 24))
        self._output_names = [o.name for o in self.session.get_outputs()]

    def predict_region(
        self,
        page: pdfium.PdfPage,
        glyphs: Sequence[Dict[str, Any]],
        rules: Sequence[Dict[str, Any]],
        bbox_pt: Tuple[float, float, float, float],
        *,
        display: bool = True,
        pad: float = 1.5,
        allow_fallback: bool = True,
    ) -> Tuple[str, bool, Dict[str, Any]]:
        """Recognize one formula region on an open PDFium page (caller holds PyPDFium2Parser.lock)."""
        nodes, bmps = extract_region_nodes(page, glyphs, rules, bbox_pt, pad=pad, bmp_size=self.bmp_size)
        n_nodes = len(nodes)
        if n_nodes == 0:
            return "", False, {"reason": "no_glyphs", "n_nodes": 0}
        if allow_fallback and any(nd.get("ambiguous_ligature") for nd in nodes):
            return "", False, {"reason": "ambiguous_ligature", "n_nodes": n_nodes}
        if not any(not nd.get("is_rule") for nd in nodes):
            return "", False, {"reason": "rules_only", "n_nodes": n_nodes}
        if n_nodes > self.max_nodes:
            return "", False, {"reason": "too_long", "n_nodes": n_nodes}

        feats = build_sequence_tensors(
            nodes, bmps, self.vocab, n_slots=self.n_slots, n_char_vocab=self.n_char_vocab
        )
        ort_in = {
            "char_ids": feats["char_ids"][None, :],
            "node_feats": feats["node_feats"][None, :, :],
            "glyph_bmps": feats["glyph_bmps"][None, :, :, :],
            "pair_feats": feats["pair_feats"][None, :, :, :],
            "valid_mask": feats["valid_mask"][None, :],
        }
        raw_outputs = self.session.run(None, ort_in)
        out_map = dict(zip(self._output_names, raw_outputs))
        arc_l = out_map["arc_logits"][0]
        rel_l = out_map["rel_logits"][0]
        kind_l = out_map["kind_logits"][0]
        fcmd_l = out_map["font_cmd_logits"][0]
        env_l = out_map["env_logits"][0]
        sym_l = out_map["sym_logits"][0]
        slot_l = out_map["slot_use_logits"][0]

        slot_use = np.argmax(slot_l, axis=-1)
        used_slots = [1 + k for k in range(self.n_slots) if int(slot_use[k]) == 1]
        off = 1 + self.n_slots
        active = used_slots + list(range(off, off + n_nodes))

        p_map, r_map, min_p, mean_p = decode_tree_with_confidence(arc_l, rel_l, active, constrained=True)

        k_ids = np.argmax(kind_l, axis=-1)
        f_ids = np.argmax(fcmd_l, axis=-1)
        e_ids = np.argmax(env_l, axis=-1)
        s_ids = np.argmax(sym_l, axis=-1)

        pred_nodes: List[Dict[str, Any]] = []
        seq_to_local: Dict[int, int] = {}
        for j, nd in enumerate(nodes):
            pos = off + j
            seq_to_local[pos] = j
            pn = dict(nd)
            kind = KINDS[int(k_ids[pos])]
            sym = CANONICAL_SYMBOLS[int(s_ids[pos])]
            if not nd.get("is_rule") and _is_protected_cjk(nd.get("char", "")):
                if kind not in ("text", "cjk"):
                    kind = "cjk"
                sym = "<PASSTHROUGH>"
            pn["kind"] = kind
            pn["font_cmd"] = FONT_CMDS[int(f_ids[pos])]
            pn["env"] = ENVS[int(e_ids[pos])]
            pn["latex_sym"] = sym
            pred_nodes.append(pn)

        for sk_idx, spos in enumerate(used_slots):
            seq_to_local[spos] = n_nodes + sk_idx
            pred_nodes.append({
                "char": "",
                "font": "SLOT",
                "size": 10.0,
                "bbox": [0.0, 0.0, 0.0, 0.0],
                "is_rule": False,
                "is_slot": True,
                "kind": KINDS[int(k_ids[spos])],
                "font_cmd": "",
                "env": ENVS[int(e_ids[spos])],
                "latex_sym": CANONICAL_SYMBOLS[int(s_ids[spos])],
            })

        parents: List[int] = []
        relations: List[str] = []
        for pos in [off + j for j in range(n_nodes)] + used_slots:
            pp = p_map.get(pos, 0)
            parents.append(-1 if pp == 0 else seq_to_local.get(pp, -1))
            relations.append(RELATIONS[r_map.get(pos, 0)])

        latex, diag = tree_to_latex(pred_nodes, parents, relations, display=display)
        reason = diag.get("reason", "unvisited_nodes")
        if diag.get("ok") and latex.strip():
            reason = "low_conf"
            if math.isfinite(min_p) and min_p >= self.min_conf:
                reason = _formula_risk(
                    pred_nodes, parents, relations, n_nodes, sym_l[off:], kind_l[off:],
                    allow_fallback=allow_fallback,
                ) or _output_risk(latex, pred_nodes, parents, relations, allow_fallback=allow_fallback) or "ok"
        elif not latex.strip():
            reason = "empty"
        ok = reason == "ok"
        info = {
            **diag,
            "ok": ok,
            "n_nodes": n_nodes,
            "min_conf": round(min_p, 4),
            "mean_conf": round(mean_p, 4),
            "reason": reason,
        }
        return latex, ok, info

    @staticmethod
    def eligible(entry: Dict[str, Any], *, allow_fallback: bool = True) -> bool:
        page = entry.get("pdf_page")
        return (
            isinstance(page, dict)
            and page.get("_source_pdf_bytes") is not None
            and page.get("_source_page_index") is not None
            and not (entry.get("ocr_enable") or entry.get("formula_tag") or entry.get("rotated"))
            and not page.get("rotation")
            and page.get("rotate_label") not in ("90", "180", "270")
            and not (page.get("_layout_quarter_turns") or page.get("_layout_rectify"))
        )

    def predict_pdf_entries(
        self,
        entries: Sequence[Dict[str, Any]],
        *,
        allow_fallback: bool = True,
        tqdm_enable: bool = True,
    ) -> List[Tuple[str, bool, str]]:
        """Batch-recognize formula entries from RapidDoc BatchAnalyze, grouping by PDF/page."""
        results: List[Tuple[str, bool, str]] = [("", False, "not_eligible") for _ in entries]
        grouped: Dict[int, Dict[str, Any]] = {}
        eligible_total = 0

        for idx, entry in enumerate(entries):
            if not self.eligible(entry, allow_fallback=allow_fallback):
                continue
            pdf_page = entry["pdf_page"]
            pdf_bytes = pdf_page["_source_pdf_bytes"]
            page_index = pdf_page["_source_page_index"]

            doc_key = id(pdf_bytes)
            bucket = grouped.setdefault(doc_key, {"pdf_bytes": pdf_bytes, "pages": defaultdict(list)})
            bucket["pages"][int(page_index)].append((idx, entry))
            eligible_total += 1

        if not eligible_total:
            return results

        with tqdm(total=eligible_total, desc="Formula-PDF Predict", disable=not tqdm_enable) as pbar:
            for bucket in grouped.values():
                pdf_doc = None
                try:
                    with PyPDFium2Parser.lock:
                        pdf_doc = pdfium.PdfDocument(bucket["pdf_bytes"])
                        n_pages = len(pdf_doc)
                    for page_index, page_items in bucket["pages"].items():
                        if not (0 <= page_index < n_pages):
                            pbar.update(len(page_items))
                            continue
                        page = None
                        try:
                            with PyPDFium2Parser.lock:
                                page = pdf_doc[page_index]
                                ok_dig, gate_reason = check_page_born_digital(page)
                                if not ok_dig:
                                    for idx, _ in page_items:
                                        results[idx] = ("", False, gate_reason)
                                    pbar.update(len(page_items))
                                    continue
                                pw, ph = page.get_size()
                                blocked, images = [], []
                                glyphs, rules, unhandled_paths = _extract_page_primitives_full(page, blocked, images)

                                for idx, entry in page_items:
                                    bbox_pt = _entry_to_bbox_pt(entry, pw, ph)
                                    if bbox_pt is None:
                                        results[idx] = ("", False, "invalid_bbox")
                                        pbar.update(1)
                                        continue
                                    if (any(_rect_intersects(box, bbox_pt) for box in blocked)
                                            or any(_image_blocks_formula(box, behind, bbox_pt) for box, behind in images)):
                                        results[idx] = ("", False, "image_or_hidden_text")
                                        pbar.update(1)
                                        continue
                                    if allow_fallback and unhandled_paths and _has_unhandled_vector_path(unhandled_paths, bbox_pt):
                                        results[idx] = ("", False, "unhandled_vector_path")
                                        pbar.update(1)
                                        continue
                                    cat_id = entry.get("formula_res", {}).get("category_id")
                                    is_disp = cat_id != CategoryId.InlineEquation
                                    latex, ok, info = self.predict_region(
                                        page, glyphs, rules, bbox_pt, display=is_disp, allow_fallback=allow_fallback
                                    )
                                    results[idx] = (latex if ok else "", ok, str(info.get("reason", "")))
                                    pbar.update(1)
                        except Exception as exc:
                            logger.warning(f"RapidFormula-PDF failed on page {page_index}: {exc}")
                            for idx, _ in page_items:
                                results[idx] = ("", False, "runtime_error")
                            pbar.update(len(page_items))
                        finally:
                            close_pdfium_child(page)
                except Exception as exc:
                    logger.warning(f"RapidFormula-PDF failed opening PDF document: {exc}")
                finally:
                    close_pdfium_document(pdf_doc)

        return results


def _entry_to_bbox_pt(
    entry: Dict[str, Any],
    page_w: float,
    page_h: float,
) -> Optional[Tuple[float, float, float, float]]:
    formula_res = entry.get("formula_res") or {}
    poly = formula_res.get("poly")
    if poly and len(poly) >= 8:
        xs = poly[0::2]
        ys = poly[1::2]
        px0, py0, px1, py1 = float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))
    else:
        bounds = entry.get("crop_bounds")
        if not bounds or len(bounds) < 4:
            return None
        px0, py0, px1, py1 = (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))

    img_shape = entry.get("page_image_shape")
    if img_shape is not None and len(img_shape) >= 2 and page_w > 0 and page_h > 0:
        img_h, img_w = float(img_shape[0]), float(img_shape[1])
        sx = img_w / page_w
        sy = img_h / page_h
    else:
        scale = float(entry.get("scale") or 0.0)
        if scale <= 0:
            return None
        sx = sy = scale

    if sx <= 0 or sy <= 0:
        return None
    x0, y0, x1, y1 = px0 / sx, py0 / sy, px1 / sx, py1 / sy
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)
