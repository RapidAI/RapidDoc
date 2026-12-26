//! Born-digital PDF formula primitive extraction and 24x24 ink bitmap rendering via PDFium.
//! Mirrors `rapid_doc/model/formula/rapid_formula_pdf.py` (Apache-2.0).

use crate::with_raw_symbols;
use pdfium_render::prelude::*;
use rapiddoc_core::{Error, ErrorCode, Limits};
use serde::{Deserialize, Serialize};
use std::ffi::{c_int, c_uint, c_ulong, c_void};
use std::path::Path;

const FPDF_PAGEOBJ_TEXT: i32 = 1;
const FPDF_PAGEOBJ_PATH: i32 = 2;
const FPDF_PAGEOBJ_IMAGE: i32 = 3;
const FPDF_PAGEOBJ_FORM: i32 = 5;
const FPDF_TEXTRENDERMODE_INVISIBLE: i32 = 3;
const FPDFBITMAP_GRAY: i32 = 1;
const FPDF_ANNOT: i32 = 0x01;
const FPDF_GRAYSCALE: i32 = 0x08;

/// Extracted glyph or horizontal rule primitive in top-left PDF point coordinates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormulaGlyphNode {
    pub ch: String,
    pub font: String,
    pub size: f32,
    pub flags: i32,
    pub bbox: [f32; 4],
    pub is_rule: bool,
    pub is_cjk: bool,
    pub is_missing: bool,
}

/// Extracted formula nodes and flat `[N, bmp_size, bmp_size]` uint8 ink bitmaps for one region.
#[derive(Debug, Clone)]
pub struct ExtractedFormulaRegion {
    pub nodes: Vec<FormulaGlyphNode>,
    pub bmps: Vec<u8>,
    pub bmp_size: usize,
    pub skip_reason: Option<&'static str>,
}

/// Result of extracting all requested formula regions on one PDF page.
#[derive(Debug, Clone)]
pub struct PageFormulaRegions {
    pub page_index: usize,
    pub page_size: [f64; 2],
    pub born_digital: bool,
    pub gate_reason: &'static str,
    pub regions: Vec<ExtractedFormulaRegion>,
}

fn error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error {
        code,
        message: message.into(),
    }
}

pub fn is_cjk_char(ch: &str) -> bool {
    let Some(c) = ch.chars().next() else {
        return false;
    };
    let cp = c as u32;
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0x3000..=0x303F).contains(&cp)
        || (0xFF00..=0xFFEF).contains(&cp)
}

pub fn is_missing_char(ch: &str) -> bool {
    let Some(c) = ch.chars().next() else {
        return true;
    };
    let cp = c as u32;
    cp < 0x20 || cp == 0xFFFD || (0xE000..=0xF8FF).contains(&cp) || cp >= 0xF0000
}

fn is_legacy_symbol_font(font_name: &str) -> bool {
    let mut f = font_name.to_ascii_lowercase();
    if let Some((_, rest)) = f.split_once('+') {
        f = rest.to_owned();
    }
    f.starts_with("symbol")
        || f.starts_with("mtextra")
        || f.starts_with("mt-extra")
        || f.starts_with("wingding")
        || f.starts_with("webding")
}

#[inline]
fn round3(v: f64) -> f32 {
    ((v * 1000.0).round() / 1000.0) as f32
}

#[inline]
fn round1(v: f32) -> f32 {
    (v as f64 * 10.0).round() as f32 / 10.0
}

fn median_f64(mut vals: Vec<f64>) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

struct DocHandle<'a> {
    api: &'a dyn PdfiumLibraryBindings,
    document: FPDF_DOCUMENT,
}

impl Drop for DocHandle<'_> {
    fn drop(&mut self) {
        unsafe {
            if !self.document.is_null() {
                crate::close_raw_document(self.api, self.document);
            }
        }
    }
}

struct PageHandle<'a> {
    api: &'a dyn PdfiumLibraryBindings,
    page: FPDF_PAGE,
    text: FPDF_TEXTPAGE,
}

impl Drop for PageHandle<'_> {
    fn drop(&mut self) {
        unsafe {
            if !self.text.is_null() {
                self.api.FPDFText_ClosePage(self.text);
            }
            if !self.page.is_null() {
                self.api.FPDF_ClosePage(self.page);
            }
        }
    }
}

struct BitmapHandle<'a> {
    api: &'a dyn PdfiumLibraryBindings,
    bitmap: FPDF_BITMAP,
}

impl Drop for BitmapHandle<'_> {
    fn drop(&mut self) {
        unsafe {
            if !self.bitmap.is_null() {
                self.api.FPDFBitmap_Destroy(self.bitmap);
            }
        }
    }
}

type FnGetTextMatrix = unsafe extern "C" fn(FPDF_TEXTPAGE, c_int, *mut FS_MATRIX) -> c_int;
type FnGetColor =
    unsafe extern "C" fn(FPDF_PAGEOBJECT, *mut c_uint, *mut c_uint, *mut c_uint, *mut c_uint) -> c_int;
type FnGetStrokeWidth = unsafe extern "C" fn(FPDF_PAGEOBJECT, *mut f32) -> c_int;

struct ExtraSyms {
    text_get_matrix: Option<FnGetTextMatrix>,
    obj_get_fill_color: Option<FnGetColor>,
    obj_get_stroke_color: Option<FnGetColor>,
    obj_get_stroke_width: Option<FnGetStrokeWidth>,
}

unsafe fn obj_bounds_tl(
    api: &dyn PdfiumLibraryBindings,
    obj: FPDF_PAGEOBJECT,
    page_h: f64,
) -> Option<[f64; 4]> {
    let (mut l, mut b, mut r, mut t) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    if api.FPDFPageObj_GetBounds(obj, &mut l, &mut b, &mut r, &mut t) == 0 {
        return None;
    }
    Some([
        l as f64,
        page_h - t as f64,
        r as f64,
        page_h - b as f64,
    ])
}

#[inline]
fn rect_intersects(a: [f64; 4], b: [f64; 4]) -> bool {
    !(a[2] < b[0] || a[0] > b[2] || a[3] < b[1] || a[1] > b[3])
}

unsafe fn check_page_born_digital(
    api: &dyn PdfiumLibraryBindings,
    page: FPDF_PAGE,
    pw: f64,
    ph: f64,
) -> (bool, &'static str) {
    let page_area = (pw * ph).max(1.0);
    let clip = [0.0, 0.0, pw, ph];
    let mut max_img_cov = 0.0f64;
    let mut total_text_objs = 0usize;
    let mut invisible_text_objs = 0usize;

    let n_objs = api.FPDFPage_CountObjects(page).max(0);
    for idx in 0..n_objs {
        let obj = api.FPDFPage_GetObject(page, idx);
        if obj.is_null() {
            continue;
        }
        let otype = api.FPDFPageObj_GetType(obj);
        let Some(bounds) = obj_bounds_tl(api, obj, ph) else {
            continue;
        };
        if otype == FPDF_PAGEOBJ_IMAGE {
            let ix0 = bounds[0].max(0.0);
            let iy0 = bounds[1].max(0.0);
            let ix1 = bounds[2].min(pw);
            let iy1 = bounds[3].min(ph);
            let cov = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0) / page_area;
            if cov > max_img_cov {
                max_img_cov = cov;
            }
        } else if otype == FPDF_PAGEOBJ_TEXT && rect_intersects(bounds, clip) {
            total_text_objs += 1;
            let rmode = api.FPDFTextObj_GetTextRenderMode(obj);
            if rmode == FPDF_TEXTRENDERMODE_INVISIBLE {
                invisible_text_objs += 1;
            }
        }
    }

    if invisible_text_objs > 0
        && total_text_objs > 0
        && (invisible_text_objs as f64 / total_text_objs as f64) >= 0.30
    {
        return (false, "dual_layer_ocr_invisible_text");
    }
    if max_img_cov >= 0.80 {
        return (false, "full_page_image_scan");
    }
    if total_text_objs == 0 {
        return (false, "no_text_layer");
    }
    (true, "ok")
}

unsafe fn is_visible_path(
    api: &dyn PdfiumLibraryBindings,
    syms: &ExtraSyms,
    obj: FPDF_PAGEOBJECT,
) -> bool {
    let (mut fill_mode, mut stroke) = (0i32, 0i32);
    if api.FPDFPath_GetDrawMode(obj, &mut fill_mode, &mut stroke) == 0 {
        return true;
    }
    if fill_mode == 0 && stroke == 0 {
        return false;
    }
    if fill_mode != 0 {
        if let Some(get_fill) = syms.obj_get_fill_color {
            let (mut r, mut g, mut b, mut a) = (0u32, 0u32, 0u32, 0u32);
            if get_fill(obj, &mut r, &mut g, &mut b, &mut a) != 0
                && a > 10
                && r.min(g).min(b) < 235
            {
                return true;
            }
        } else {
            return true;
        }
    }
    if stroke != 0 {
        if let Some(get_stroke) = syms.obj_get_stroke_color {
            let (mut r, mut g, mut b, mut a) = (0u32, 0u32, 0u32, 0u32);
            if get_stroke(obj, &mut r, &mut g, &mut b, &mut a) != 0
                && a > 10
                && r.min(g).min(b) < 235
            {
                return true;
            }
        } else {
            return true;
        }
    }
    false
}

fn image_blocks_formula(b: [f64; 4], behind: bool, r: [f64; 4]) -> bool {
    let dx = b[2].min(r[2]) - b[0].max(r[0]);
    let dy = b[3].min(r[3]) - b[1].max(r[1]);
    dx.min(dy) > 0.25
        && !(behind && b[0] <= r[0] && b[1] <= r[1] && b[2] >= r[2] && b[3] >= r[3])
}

#[allow(clippy::too_many_arguments)]
unsafe fn collect_paths_from_container(
    api: &dyn PdfiumLibraryBindings,
    syms: &ExtraSyms,
    container: usize,
    is_form: bool,
    page_w: f64,
    page_h: f64,
    rules: &mut Vec<FormulaGlyphNode>,
    strokes: &mut Vec<[f64; 4]>,
    other_paths: &mut Vec<[f64; 4]>,
    blocked: &mut Vec<[f64; 4]>,
    images: &mut Vec<([f64; 4], bool)>,
    form_bounds: Option<[f64; 4]>,
    transform: [f64; 4],
    depth: usize,
) {
    if depth > 4 {
        blocked.extend(form_bounds);
        return;
    }
    let count = if is_form {
        api.FPDFFormObj_CountObjects(container as FPDF_PAGEOBJECT)
    } else {
        api.FPDFPage_CountObjects(container as FPDF_PAGE)
    };
    let mut seen_content = false;
    for idx in 0..count.max(0) {
        let obj = if is_form {
            api.FPDFFormObj_GetObject(container as FPDF_PAGEOBJECT, idx as c_ulong)
        } else {
            api.FPDFPage_GetObject(container as FPDF_PAGE, idx)
        };
        if obj.is_null() {
            continue;
        }
        let otype = api.FPDFPageObj_GetType(obj);
        seen_content |= matches!(otype, FPDF_PAGEOBJ_TEXT | FPDF_PAGEOBJ_FORM);
        let [sx, sy, tx, ty] = transform;
        if otype == FPDF_PAGEOBJ_FORM {
            let bounds = form_bounds.or_else(|| obj_bounds_tl(api, obj, page_h));
            let mut m = FS_MATRIX { a: 0., b: 0., c: 0., d: 0., e: 0., f: 0. };
            if api.FPDFPageObj_GetMatrix(obj, &mut m) == 0
                || m.b != 0. || m.c != 0. || m.a <= 0. || m.d <= 0.
            {
                blocked.extend(bounds);
                continue;
            }
            collect_paths_from_container(
                api,
                syms,
                obj as usize,
                true,
                page_w,
                page_h,
                rules,
                strokes,
                other_paths,
                blocked,
                images,
                bounds,
                [sx * m.a as f64, sy * m.d as f64, sx * m.e as f64 + tx, sy * m.f as f64 + ty],
                depth + 1,
            );
        } else if otype == FPDF_PAGEOBJ_IMAGE && !is_form {
            if let Some(b) = obj_bounds_tl(api, obj, page_h) {
                let area = (b[2].min(page_w) - b[0].max(0.)).max(0.)
                    * (b[3].min(page_h) - b[1].max(0.)).max(0.);
                images.push((b, !seen_content && area >= 0.20 * page_w * page_h));
            }
        } else if otype == FPDF_PAGEOBJ_IMAGE
            || (otype == FPDF_PAGEOBJ_TEXT
                && api.FPDFTextObj_GetTextRenderMode(obj) == FPDF_TEXTRENDERMODE_INVISIBLE)
        {
            // Form children use local coordinates. Gate their enclosing page object.
            blocked.extend(form_bounds.or_else(|| obj_bounds_tl(api, obj, page_h)));
        } else if otype == FPDF_PAGEOBJ_PATH {
            let Some([x0, y0, x1, y1]) = obj_bounds_tl(api, obj, page_h) else {
                continue;
            };
            if !is_visible_path(api, syms, obj) {
                continue;
            }
            // Glyph boxes are page-relative. Form paths use a bottom-left local origin.
            let [x0, y0, x1, y1] = if is_form {
                let top = |y| page_h - (sy * (page_h - y) + ty);
                [sx * x0 + tx, top(y0), sx * x1 + tx, top(y1)]
            } else {
                [x0, y0, x1, y1]
            };
            let w = x1 - x0;
            let h = y1 - y0;
            if w >= 2.0 && (0.0..=3.5).contains(&h) && w > h * 2.2 {
                let mut lw = 0.0f32;
                if let Some(get_lw) = syms.obj_get_stroke_width {
                    get_lw(obj, &mut lw);
                }
                let y_mid = (y0 + y1) * 0.5;
                let half_h = (h * 0.5).max(lw as f64 * sy * 0.5).max(0.25);
                rules.push(FormulaGlyphNode {
                    ch: "-".into(),
                    font: "RULE".into(),
                    size: round3(half_h * 2.0),
                    flags: 0,
                    bbox: [
                        round3(x0),
                        round3(y_mid - half_h),
                        round3(x1),
                        round3(y_mid + half_h),
                    ],
                    is_rule: true,
                    is_cjk: false,
                    is_missing: false,
                });
            } else {
                if (0.5..=16.0).contains(&w) && (0.5..=45.0).contains(&h) {
                    strokes.push([x0, y0, x1, y1]);
                }
                if w.max(h) >= 2.5 && w <= 0.7 * page_w && h <= 0.4 * page_h {
                    other_paths.push([x0, y0, x1, y1]);
                }
            }
        }
    }
}

fn recover_vector_radicals(
    glyphs: &mut Vec<FormulaGlyphNode>,
    rules: &[FormulaGlyphNode],
    strokes: &[[f64; 4]],
) -> Vec<[f64; 4]> {
    let mut covered_radicals = Vec::new();
    if rules.is_empty() || strokes.is_empty() {
        return covered_radicals;
    }
    for r in rules {
        let [rx0, ry0, rx1, _ry1] = r.bbox.map(f64::from);
        if rx1 - rx0 < 4.0 {
            continue;
        }
        let diag: Vec<[f64; 4]> = strokes
            .iter()
            .copied()
            .filter(|s| {
                (s[2] - rx0).abs() <= 2.5
                    && (s[1] - ry0).abs() <= 2.5
                    && (s[3] - s[1]) >= 5.0
                    && (s[2] - s[0]) <= 12.0
            })
            .collect();
        if diag.is_empty() {
            continue;
        }
        let max_y1 = diag.iter().map(|s| s[3]).fold(f64::NEG_INFINITY, f64::max);
        let min_y0 = diag
            .iter()
            .map(|s| s[1])
            .fold(ry0, f64::min);
        let cluster: Vec<[f64; 4]> = strokes
            .iter()
            .copied()
            .filter(|s| {
                s[0] >= rx0 - 12.0
                    && s[0] <= rx0 + 1.5
                    && s[2] <= rx0 + 2.5
                    && s[1] >= min_y0 - 1.5
                    && s[3] <= max_y1 + 2.0
            })
            .collect();
        if cluster.is_empty() {
            continue;
        }
        let hx0 = cluster.iter().map(|s| s[0]).fold(f64::INFINITY, f64::min);
        let hy0 = cluster.iter().map(|s| s[1]).fold(min_y0, f64::min);
        let hx1 = cluster
            .iter()
            .map(|s| s[2])
            .fold(rx0 + 0.5, f64::max);
        let hy1 = cluster.iter().map(|s| s[3]).fold(max_y1, f64::max);
        covered_radicals.push([hx0 - 1.5, hy0 - 1.5, rx1 + 1.5, hy1 + 1.5]);

        let hcx = (hx0 + hx1) * 0.5;
        let hcy = (hy0 + hy1) * 0.5;
        let already_exists = glyphs.iter().any(|g| {
            !g.is_rule
                && (((g.bbox[0] as f64 + g.bbox[2] as f64) * 0.5) - hcx).abs() <= 3.0
                && (((g.bbox[1] as f64 + g.bbox[3] as f64) * 0.5) - hcy).abs() <= 4.0
        });
        if already_exists {
            continue;
        }
        glyphs.push(FormulaGlyphNode {
            ch: "\u{221a}".into(),
            font: "VectorRad".into(),
            size: round3((hy1 - hy0).max(6.0)),
            flags: 0,
            bbox: [round3(hx0), round3(hy0), round3(hx1), round3(hy1)],
            is_rule: false,
            is_cjk: false,
            is_missing: false,
        });
    }
    covered_radicals
}

unsafe fn get_font_info(
    api: &dyn PdfiumLibraryBindings,
    text: FPDF_TEXTPAGE,
    char_idx: i32,
) -> (String, i32) {
    let mut flags: c_int = 0;
    let n_bytes = api.FPDFText_GetFontInfo(text, char_idx, std::ptr::null_mut(), 0, &mut flags);
    if n_bytes <= 1 {
        return (String::new(), flags);
    }
    let mut buf = vec![0u8; n_bytes as usize];
    api.FPDFText_GetFontInfo(
        text,
        char_idx,
        buf.as_mut_ptr().cast::<c_void>(),
        n_bytes,
        &mut flags,
    );
    if let Some(pos) = buf.iter().position(|&b| b == 0) {
        buf.truncate(pos);
    }
    (String::from_utf8_lossy(&buf).into_owned(), flags)
}

unsafe fn extract_page_primitives_full(
    api: &dyn PdfiumLibraryBindings,
    syms: &ExtraSyms,
    page: FPDF_PAGE,
    text: FPDF_TEXTPAGE,
    pw: f64,
    ph: f64,
    blocked: &mut Vec<[f64; 4]>,
    images: &mut Vec<([f64; 4], bool)>,
) -> (Vec<FormulaGlyphNode>, Vec<FormulaGlyphNode>, Vec<[f64; 4]>) {
    let mut glyphs = Vec::new();
    let n_chars = api.FPDFText_CountChars(text).max(0);
    let mut i = 0i32;
    while i < n_chars {
        let mut cp = api.FPDFText_GetUnicode(text, i);
        // Zero may encode a visible CMEX fence. Keep its box and ink.
        let char_idx = i;
        if (0xD800..=0xDBFF).contains(&cp) && (i + 1) < n_chars {
            let cp2 = api.FPDFText_GetUnicode(text, i + 1);
            if (0xDC00..=0xDFFF).contains(&cp2) {
                cp = ((cp - 0xD800) << 10) + (cp2 - 0xDC00) + 0x10000;
                i += 2;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }

        let Some(ch_scalar) = char::from_u32(cp) else {
            continue;
        };
        // Never skip 0x09..0x0D by whitespace: pdfLaTeX Type1 fonts (CMMI/CMEX) encode math glyphs there.
        if matches!(cp, 0x20 | 0xA0 | 0xFE00..=0xFE0F | 0xE0100..=0xE01EF) {
            continue;
        }
        let (mut left, mut right, mut bottom, mut top) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        if api.FPDFText_GetCharBox(text, char_idx, &mut left, &mut right, &mut bottom, &mut top)
            == 0
        {
            continue;
        }
        let x0 = left;
        let y0 = ph - top;
        let x1 = right;
        let y1 = ph - bottom;
        if x1 - x0 <= 0.05 && y1 - y0 <= 0.05 {
            continue;
        }
        let raw_size = api.FPDFText_GetFontSize(text, char_idx);
        let size = if let Some(get_mat) = syms.text_get_matrix {
            let mut mat = FS_MATRIX {
                a: 0.0,
                b: 0.0,
                c: 0.0,
                d: 0.0,
                e: 0.0,
                f: 0.0,
            };
            if get_mat(text, char_idx, &mut mat) != 0 {
                let m_scale = (mat.c as f64).hypot(mat.d as f64);
                if m_scale > 1e-3 {
                    raw_size * m_scale
                } else {
                    raw_size
                }
            } else {
                raw_size
            }
        } else {
            raw_size
        };
        let (font_name, flags) = get_font_info(api, text, char_idx);
        if font_name.is_empty() && matches!(cp, 0x09 | 0x0A | 0x0D) {
            continue;
        }
        let ch_str = if cp == 0 || is_legacy_symbol_font(&font_name) {
            String::new()
        } else {
            ch_scalar.to_string()
        };
        let is_cjk = is_cjk_char(&ch_str);
        let is_missing = is_missing_char(&ch_str);
        glyphs.push(FormulaGlyphNode {
            ch: ch_str,
            font: font_name,
            size: round3(size),
            flags,
            bbox: [round3(x0), round3(y0), round3(x1), round3(y1)],
            is_rule: false,
            is_cjk,
            is_missing,
        });
    }

    let mut rules = Vec::new();
    let mut strokes = Vec::new();
    let mut other_paths = Vec::new();
    collect_paths_from_container(
        api,
        syms,
        page as usize,
        false,
        pw,
        ph,
        &mut rules,
        &mut strokes,
        &mut other_paths,
        blocked,
        images,
        None,
        [1., 1., 0., 0.],
        0,
    );
    let covered_radicals = recover_vector_radicals(&mut glyphs, &rules, &strokes);

    let unhandled_paths: Vec<[f64; 4]> = other_paths
        .into_iter()
        .filter(|b| {
            !covered_radicals
                .iter()
                .any(|r| b[0] >= r[0] && b[1] >= r[1] && b[2] <= r[2] && b[3] <= r[3])
        })
        .collect();

    (glyphs, rules, unhandled_paths)
}

fn has_unhandled_vector_path(unhandled_paths: &[[f64; 4]], bbox_pt: [f64; 4], pad: f64) -> bool {
    let x0 = bbox_pt[0] - pad;
    let y0 = bbox_pt[1] - pad;
    let x1 = bbox_pt[2] + pad;
    let y1 = bbox_pt[3] + pad;
    unhandled_paths.iter().any(|p| {
        let cx = (p[0] + p[2]) * 0.5;
        let cy = (p[1] + p[3]) * 0.5;
        x0 <= cx && cx <= x1 && y0 <= cy && cy <= y1
    })
}

/// Area-average downsample matching OpenCV's `INTER_AREA`.
fn resize_area(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut dst = vec![0u8; dw * dh];
    let scale_x = sw as f64 / dw as f64;
    let scale_y = sh as f64 / dh as f64;
    let inv_area = 1.0 / (scale_x * scale_y);
    for dy in 0..dh {
        let sy0 = dy as f64 * scale_y;
        let sy1 = (dy + 1) as f64 * scale_y;
        let iy0 = sy0.floor() as usize;
        let iy1 = (sy1.ceil() as usize).min(sh);
        for dx in 0..dw {
            let sx0 = dx as f64 * scale_x;
            let sx1 = (dx + 1) as f64 * scale_x;
            let ix0 = sx0.floor() as usize;
            let ix1 = (sx1.ceil() as usize).min(sw);
            let mut acc = 0.0f64;
            for iy in iy0..iy1 {
                let wy = ((iy + 1) as f64).min(sy1) - (iy as f64).max(sy0);
                let row = iy * sw;
                for ix in ix0..ix1 {
                    let wx = ((ix + 1) as f64).min(sx1) - (ix as f64).max(sx0);
                    acc += src[row + ix] as f64 * wx * wy;
                }
            }
            dst[dy * dw + dx] = (acc * inv_area).round().clamp(0.0, 255.0) as u8;
        }
    }
    dst
}

/// Bilinear resize matching OpenCV's `INTER_LINEAR`.
fn resize_linear(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut dst = vec![0u8; dw * dh];
    let scale_x = sw as f64 / dw as f64;
    let scale_y = sh as f64 / dh as f64;
    for dy in 0..dh {
        let fy = ((dy as f64 + 0.5) * scale_y - 0.5).clamp(0.0, (sh - 1) as f64);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f64;
        for dx in 0..dw {
            let fx = ((dx as f64 + 0.5) * scale_x - 0.5).clamp(0.0, (sw - 1) as f64);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f64;
            let v00 = src[y0 * sw + x0] as f64;
            let v10 = src[y0 * sw + x1] as f64;
            let v01 = src[y1 * sw + x0] as f64;
            let v11 = src[y1 * sw + x1] as f64;
            let v = (v00 * (1.0 - wx) + v10 * wx) * (1.0 - wy)
                + (v01 * (1.0 - wx) + v11 * wx) * wy;
            dst[dy * dw + dx] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    dst
}

unsafe fn render_glyph_bitmaps(
    api: &dyn PdfiumLibraryBindings,
    page: FPDF_PAGE,
    pw: f64,
    ph: f64,
    nodes: &[FormulaGlyphNode],
    bmp_size: usize,
) -> Vec<u8> {
    let n = nodes.len();
    let mut out = vec![0u8; n * bmp_size * bmp_size];
    let glyph_sizes: Vec<f64> = nodes
        .iter()
        .filter(|nd| !nd.is_rule && nd.size > 0.0)
        .map(|nd| nd.size as f64)
        .collect();
    if glyph_sizes.is_empty() {
        return out;
    }

    let em = median_f64(glyph_sizes);
    let mut scale = (48.0 / em.max(4.0)).min(8.0);

    let min_x0 = nodes
        .iter()
        .map(|nd| nd.bbox[0] as f64)
        .fold(f64::INFINITY, f64::min);
    let min_y0 = nodes
        .iter()
        .map(|nd| nd.bbox[1] as f64)
        .fold(f64::INFINITY, f64::min);
    let max_x1 = nodes
        .iter()
        .map(|nd| nd.bbox[2] as f64)
        .fold(f64::NEG_INFINITY, f64::max);
    let max_y1 = nodes
        .iter()
        .map(|nd| nd.bbox[3] as f64)
        .fold(f64::NEG_INFINITY, f64::max);

    let cx0 = (min_x0 - 2.0).max(0.0);
    let cy0 = (min_y0 - 2.0).max(0.0);
    let cx1 = (max_x1 + 2.0).min(pw);
    let cy1 = (max_y1 + 2.0).min(ph);

    let max_dim = ((cx1 - cx0) * scale).max((cy1 - cy0) * scale).max(1.0);
    if max_dim > 4096.0 {
        scale *= 4096.0 / max_dim;
    }

    // Match pypdfium2 PdfPage.render(scale=scale, crop=(left, bottom, right, top), grayscale=True)
    // exactly using ceil() on full page dimensions and crop margins.
    let src_w = (pw * scale).ceil() as i32;
    let src_h = (ph * scale).ceil() as i32;
    let crop_l = (cx0 * scale).ceil() as i32;
    let crop_b = ((ph - cy1).max(0.0) * scale).ceil() as i32;
    let crop_r = ((pw - cx1).max(0.0) * scale).ceil() as i32;
    let crop_t = (cy0 * scale).ceil() as i32;
    let bw_i = (src_w - crop_l - crop_r).max(1);
    let bh_i = (src_h - crop_b - crop_t).max(1);
    let bw = bw_i as usize;
    let bh = bh_i as usize;
    if bw > 8192 || bh > 8192 || bw.saturating_mul(bh) > 16_777_216 {
        return out;
    }

    let bitmap = api.FPDFBitmap_CreateEx(
        bw_i,
        bh_i,
        FPDFBITMAP_GRAY,
        std::ptr::null_mut(),
        0,
    );
    if bitmap.is_null() {
        return out;
    }
    let bmp_guard = BitmapHandle { api, bitmap };
    api.FPDFBitmap_FillRect(bmp_guard.bitmap, 0, 0, bw_i, bh_i, 0xffffffff);
    api.FPDF_RenderPageBitmap(
        bmp_guard.bitmap,
        page,
        -crop_l,
        -crop_t,
        src_w,
        src_h,
        0,
        FPDF_ANNOT | FPDF_GRAYSCALE,
    );

    let stride = api.FPDFBitmap_GetStride(bmp_guard.bitmap).max(0) as usize;
    let raw = api.FPDFBitmap_GetBuffer_as_vec(bmp_guard.bitmap);
    if stride < bw || raw.len() < bh.saturating_mul(stride) {
        return out;
    }

    let mut ink = vec![0u8; bw * bh];
    for y in 0..bh {
        let src_row = &raw[y * stride..y * stride + bw];
        let dst_row = &mut ink[y * bw..(y + 1) * bw];
        for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
            *d = 255u8.saturating_sub(s);
        }
    }

    for (i, nd) in nodes.iter().enumerate() {
        if nd.is_rule {
            continue;
        }
        let x0 = nd.bbox[0] as f64;
        let y0 = nd.bbox[1] as f64;
        let x1 = nd.bbox[2] as f64;
        let y1 = nd.bbox[3] as f64;
        let rx0 = ((x0 - cx0) * scale).max(0.0);
        let ry0 = ((y0 - cy0) * scale).max(0.0);
        let rx1 = ((x1 - cx0) * scale).min(bw as f64);
        let ry1 = ((y1 - cy0) * scale).min(bh as f64);
        let rw = rx1 - rx0;
        let rh = ry1 - ry0;
        if rw < 0.5 || rh < 0.5 {
            continue;
        }
        let ix0 = (rx0.floor() as usize).min(bw);
        let iy0 = (ry0.floor() as usize).min(bh);
        let ix1 = (rx1.ceil() as usize).min(bw);
        let iy1 = (ry1.ceil() as usize).min(bh);
        let pw_p = ix1.saturating_sub(ix0);
        let ph_p = iy1.saturating_sub(iy0);
        if pw_p == 0 || ph_p == 0 {
            continue;
        }
        let mut patch = Vec::with_capacity(pw_p * ph_p);
        for py in iy0..iy1 {
            patch.extend_from_slice(&ink[py * bw + ix0..py * bw + ix1]);
        }
        let f = bmp_size as f64 / rw.max(rh);
        let tw = (rw * f).round().clamp(1.0, bmp_size as f64) as usize;
        let th = (rh * f).round().clamp(1.0, bmp_size as f64) as usize;
        let resized = if pw_p >= tw && ph_p >= th {
            resize_area(&patch, pw_p, ph_p, tw, th)
        } else {
            resize_linear(&patch, pw_p, ph_p, tw, th)
        };
        let off_x = (bmp_size - tw) / 2;
        let off_y = (bmp_size - th) / 2;
        let base = i * bmp_size * bmp_size;
        for ry in 0..th {
            let dst_start = base + (off_y + ry) * bmp_size + off_x;
            let src_start = ry * tw;
            out[dst_start..dst_start + tw].copy_from_slice(&resized[src_start..src_start + tw]);
        }
    }
    out
}

/// Extract formula primitives and 24x24 ink bitmaps across multiple pages in one PDFium session.
#[allow(clippy::too_many_arguments)]
pub fn extract_document_regions(
    library: &Path,
    bytes: &[u8],
    page_requests: &[(usize, Vec<[f64; 4]>)],
    allow_fallback: bool,
    pad: f64,
    bmp_size: usize,
    password: Option<&str>,
    limits: &Limits,
) -> Result<Vec<PageFormulaRegions>, Error> {
    limits.check_input(bytes)?;
    if password.is_some_and(|p| p.contains('\0')) {
        return Err(error(ErrorCode::InvalidInput, "密码包含NUL"));
    }
    if page_requests.is_empty() {
        return Ok(Vec::new());
    }

    with_raw_symbols(library, |api, symbols| unsafe {
        let doc_guard = DocHandle {
            api,
            document: crate::open_raw_document(api, bytes, password),
        };
        if doc_guard.document.is_null() {
            let code = if matches!(api.FPDF_GetLastError(), 4 | 5) {
                ErrorCode::Encrypted
            } else {
                ErrorCode::CorruptDocument
            };
            return Err(error(code, "无法打开PDF"));
        }
        let n_pages = api.FPDF_GetPageCount(doc_guard.document).max(0) as usize;
        if n_pages > limits.max_pages {
            return Err(error(ErrorCode::ResourceLimit, "文档页数超过限制"));
        }

        let syms = ExtraSyms {
            text_get_matrix: symbols
                .get::<*const c_void>(b"FPDFText_GetMatrix\0")
                .ok()
                .map(|s| std::mem::transmute::<*const c_void, FnGetTextMatrix>(*s)),
            obj_get_fill_color: symbols
                .get::<*const c_void>(b"FPDFPageObj_GetFillColor\0")
                .ok()
                .map(|s| std::mem::transmute::<*const c_void, FnGetColor>(*s)),
            obj_get_stroke_color: symbols
                .get::<*const c_void>(b"FPDFPageObj_GetStrokeColor\0")
                .ok()
                .map(|s| std::mem::transmute::<*const c_void, FnGetColor>(*s)),
            obj_get_stroke_width: symbols
                .get::<*const c_void>(b"FPDFPageObj_GetStrokeWidth\0")
                .ok()
                .map(|s| std::mem::transmute::<*const c_void, FnGetStrokeWidth>(*s)),
        };

        let mut results = Vec::with_capacity(page_requests.len());
        for (page_index, bboxes_pt) in page_requests {
            if *page_index >= n_pages {
                results.push(PageFormulaRegions {
                    page_index: *page_index,
                    page_size: [0.0, 0.0],
                    born_digital: false,
                    gate_reason: "page_out_of_range",
                    regions: bboxes_pt
                        .iter()
                        .map(|_| ExtractedFormulaRegion {
                            nodes: Vec::new(),
                            bmps: Vec::new(),
                            bmp_size,
                            skip_reason: Some("page_out_of_range"),
                        })
                        .collect(),
                });
                continue;
            }
            let page = api.FPDF_LoadPage(doc_guard.document, *page_index as i32);
            if page.is_null() {
                results.push(PageFormulaRegions {
                    page_index: *page_index,
                    page_size: [0.0, 0.0],
                    born_digital: false,
                    gate_reason: "page_load_failed",
                    regions: bboxes_pt
                        .iter()
                        .map(|_| ExtractedFormulaRegion {
                            nodes: Vec::new(),
                            bmps: Vec::new(),
                            bmp_size,
                            skip_reason: Some("page_load_failed"),
                        })
                        .collect(),
                });
                continue;
            }
            let mut page_guard = PageHandle {
                api,
                page,
                text: std::ptr::null_mut(),
            };
            let pw = api.FPDF_GetPageWidthF(page_guard.page) as f64;
            let ph = api.FPDF_GetPageHeightF(page_guard.page) as f64;
            let (born_digital, gate_reason) = check_page_born_digital(api, page_guard.page, pw, ph);
            if !born_digital {
                results.push(PageFormulaRegions {
                    page_index: *page_index,
                    page_size: [pw, ph],
                    born_digital: false,
                    gate_reason,
                    regions: bboxes_pt
                        .iter()
                        .map(|_| ExtractedFormulaRegion {
                            nodes: Vec::new(),
                            bmps: Vec::new(),
                            bmp_size,
                            skip_reason: Some(gate_reason),
                        })
                        .collect(),
                });
                continue;
            }
            page_guard.text = api.FPDFText_LoadPage(page_guard.page);
            if page_guard.text.is_null() {
                results.push(PageFormulaRegions {
                    page_index: *page_index,
                    page_size: [pw, ph],
                    born_digital: false,
                    gate_reason: "textpage_load_failed",
                    regions: bboxes_pt
                        .iter()
                        .map(|_| ExtractedFormulaRegion {
                            nodes: Vec::new(),
                            bmps: Vec::new(),
                            bmp_size,
                            skip_reason: Some("textpage_load_failed"),
                        })
                        .collect(),
                });
                continue;
            }

            let mut blocked = Vec::new();
            let mut images = Vec::new();
            let (glyphs, rules, unhandled_paths) = extract_page_primitives_full(
                api, &syms, page_guard.page, page_guard.text, pw, ph, &mut blocked, &mut images,
            );

            let mut regions = Vec::with_capacity(bboxes_pt.len());
            for &bbox_pt in bboxes_pt {
                if !bbox_pt.iter().all(|v| v.is_finite())
                    || bbox_pt[2] <= bbox_pt[0]
                    || bbox_pt[3] <= bbox_pt[1]
                {
                    regions.push(ExtractedFormulaRegion {
                        nodes: Vec::new(),
                        bmps: Vec::new(),
                        bmp_size,
                        skip_reason: Some("invalid_bbox"),
                    });
                    continue;
                }
                if blocked.iter().any(|&b| rect_intersects(b, bbox_pt))
                    || images.iter().any(|&(b, behind)| image_blocks_formula(b, behind, bbox_pt))
                {
                    regions.push(ExtractedFormulaRegion {
                        nodes: Vec::new(),
                        bmps: Vec::new(),
                        bmp_size,
                        skip_reason: Some("image_or_hidden_text"),
                    });
                    continue;
                }
                if allow_fallback
                    && !unhandled_paths.is_empty()
                    && has_unhandled_vector_path(&unhandled_paths, bbox_pt, pad)
                {
                    regions.push(ExtractedFormulaRegion {
                        nodes: Vec::new(),
                        bmps: Vec::new(),
                        bmp_size,
                        skip_reason: Some("unhandled_vector_path"),
                    });
                    continue;
                }

                let x0 = bbox_pt[0] - pad;
                let y0 = bbox_pt[1] - pad;
                let x1 = bbox_pt[2] + pad;
                let y1 = bbox_pt[3] + pad;
                let inside = |b: [f32; 4]| {
                    let cx = (b[0] as f64 + b[2] as f64) * 0.5;
                    let cy = (b[1] as f64 + b[3] as f64) * 0.5;
                    x0 <= cx && cx <= x1 && y0 <= cy && cy <= y1
                };
                let mut nodes: Vec<FormulaGlyphNode> = glyphs
                    .iter()
                    .filter(|g| inside(g.bbox))
                    .cloned()
                    .collect();
                nodes.extend(rules.iter().filter(|r| inside(r.bbox)).cloned());
                nodes.sort_by(|a, b| {
                    round1(a.bbox[0])
                        .total_cmp(&round1(b.bbox[0]))
                        .then(round1(a.bbox[1]).total_cmp(&round1(b.bbox[1])))
                });

                if nodes.is_empty() {
                    regions.push(ExtractedFormulaRegion {
                        nodes,
                        bmps: Vec::new(),
                        bmp_size,
                        skip_reason: Some("no_glyphs"),
                    });
                    continue;
                }
                // Eliminate exact duplicate paint operations, not nearby letters.
                let mut seen = std::collections::HashSet::new();
                let mut ambiguous_ligature = false;
                nodes.retain(|nd| {
                    let keep = nd.is_rule || nd.ch.is_empty()
                        || seen.insert((nd.ch.clone(), nd.font.clone(), nd.bbox.map(f32::to_bits)));
                    // PDFium assigns both letters of an ff ligature the same box.
                    ambiguous_ligature |= !keep && nd.ch == "f";
                    keep
                });
                if (allow_fallback && ambiguous_ligature) || !nodes.iter().any(|nd| !nd.is_rule) {
                    regions.push(ExtractedFormulaRegion {
                        nodes,
                        bmps: Vec::new(),
                        bmp_size,
                        skip_reason: Some(if ambiguous_ligature { "ambiguous_ligature" } else { "rules_only" }),
                    });
                    continue;
                }

                let bmps =
                    render_glyph_bitmaps(api, page_guard.page, pw, ph, &nodes, bmp_size);
                regions.push(ExtractedFormulaRegion {
                    nodes,
                    bmps,
                    bmp_size,
                    skip_reason: None,
                });
            }

            results.push(PageFormulaRegions {
                page_index: *page_index,
                page_size: [pw, ph],
                born_digital: true,
                gate_reason: "ok",
                regions,
            });
        }
        Ok(results)
    })
}

/// Extract formula primitives for pixel-space bboxes `[x0, y0, x1, y1]` on a rendered page image `(img_w, img_h)`.
#[allow(clippy::too_many_arguments)]
pub fn extract_page_regions_from_pixels(
    library: &Path,
    bytes: &[u8],
    page_index: usize,
    pixel_bboxes: &[[f64; 4]],
    img_w: f64,
    img_h: f64,
    fallback_scale: f64,
    allow_fallback: bool,
    pad: f64,
    bmp_size: usize,
    password: Option<&str>,
    limits: &Limits,
) -> Result<PageFormulaRegions, Error> {
    limits.check_input(bytes)?;
    let (pw, ph) = crate::with_raw(library, |api| unsafe {
        let doc = crate::open_raw_document(api, bytes, password);
        if doc.is_null() {
            return Err(error(ErrorCode::CorruptDocument, "无法打开PDF"));
        }
        let doc_guard = DocHandle { api, document: doc };
        let page = api.FPDF_LoadPage(doc_guard.document, page_index as i32);
        if page.is_null() {
            return Err(error(ErrorCode::CorruptDocument, "无法打开PDF页"));
        }
        let page_guard = PageHandle {
            api,
            page,
            text: std::ptr::null_mut(),
        };
        Ok((
            api.FPDF_GetPageWidthF(page_guard.page) as f64,
            api.FPDF_GetPageHeightF(page_guard.page) as f64,
        ))
    })?;
    let (sx, sy) = if pw > 0.0 && ph > 0.0 && img_w > 0.0 && img_h > 0.0 {
        (img_w / pw, img_h / ph)
    } else if fallback_scale > 0.0 {
        (fallback_scale, fallback_scale)
    } else {
        return Err(error(ErrorCode::InvalidInput, "无效页面缩放比例"));
    };
    let bboxes_pt: Vec<[f64; 4]> = pixel_bboxes
        .iter()
        .map(|&[x0, y0, x1, y1]| [x0 / sx, y0 / sy, x1 / sx, y1 / sy])
        .collect();
    extract_page_regions(
        library,
        bytes,
        page_index,
        &bboxes_pt,
        allow_fallback,
        pad,
        bmp_size,
        password,
        limits,
    )
}

/// Convenience single-page wrapper around `extract_document_regions`.
#[allow(clippy::too_many_arguments)]
pub fn extract_page_regions(
    library: &Path,
    bytes: &[u8],
    page_index: usize,
    bboxes_pt: &[[f64; 4]],
    allow_fallback: bool,
    pad: f64,
    bmp_size: usize,
    password: Option<&str>,
    limits: &Limits,
) -> Result<PageFormulaRegions, Error> {
    let mut out = extract_document_regions(
        library,
        bytes,
        &[(page_index, bboxes_pt.to_vec())],
        allow_fallback,
        pad,
        bmp_size,
        password,
        limits,
    )?;
    Ok(out.pop().unwrap_or(PageFormulaRegions {
        page_index,
        page_size: [0.0, 0.0],
        born_digital: false,
        gate_reason: "empty",
        regions: Vec::new(),
    }))
}
