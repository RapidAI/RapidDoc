//! DOCX/DOC pure-native two-tier pagination: exact XML break signals first,
//! with geometry + metadata page-count calibration when soft breaks are absent.
use super::{attr, child, is_word};
use crate::package::{namespace_family, Package};
use roxmltree::Node;
use std::collections::{BTreeMap, HashMap, HashSet};

pub const DEFAULT_PAGE_WIDTH_PT: f64 = 595.3;
pub const DEFAULT_PAGE_HEIGHT_PT: f64 = 841.9;
pub const DEFAULT_MARGIN_LR_PT: f64 = 90.0;
pub const DEFAULT_MARGIN_TB_PT: f64 = 72.0;

fn parse_i64(value: Option<&str>) -> Option<i64> {
    value?.trim().parse::<i64>().ok()
}

fn ooxml_bool_on(node: Node<'_, '_>) -> bool {
    match attr(node, "val") {
        None => true,
        Some(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"),
    }
}

fn is_skip_subtree(node: Node<'_, '_>) -> bool {
    if !node.is_element() {
        return false;
    }
    let name = node.tag_name().name();
    let ns = node.tag_name().namespace();
    (name == "txbxContent" && crate::package::word_namespace(ns))
        || (name == "textbox" && ns == Some("urn:schemas-microsoft-com:vml"))
        || (name == "Fallback"
            && ns.is_some_and(|u| u.contains("markup-compatibility")))
}

fn is_wp_extent(node: Node<'_, '_>) -> bool {
    node.is_element()
        && node.tag_name().name() == "extent"
        && namespace_family(node.tag_name().namespace(), "drawingml/wordprocessingDrawing")
}

fn is_math_node(node: Node<'_, '_>) -> bool {
    node.is_element()
        && matches!(node.tag_name().name(), "oMath" | "oMathPara")
        && namespace_family(node.tag_name().namespace(), "math")
}

fn is_content_node(node: Node<'_, '_>) -> bool {
    if !node.is_element() {
        return false;
    }
    if is_math_node(node) {
        return true;
    }
    if crate::package::word_namespace(node.tag_name().namespace()) {
        return matches!(
            node.tag_name().name(),
            "t" | "drawing" | "pict" | "object"
        );
    }
    false
}

/// Read `<Pages>` from `docProps/app.xml` when present and positive.
pub fn read_app_page_count(package: &mut Package) -> Option<usize> {
    let xml = package.read_xml("docProps/app.xml").ok().flatten()?;
    let doc = crate::xml::parse(&xml).ok()?;
    for node in doc.descendants() {
        if node.is_element() && node.tag_name().name() == "Pages" {
            if let Some(n) = parse_i64(node.text()).filter(|&n| n > 0) {
                return usize::try_from(n).ok();
            }
        }
    }
    None
}

#[derive(Debug, Clone, Copy)]
pub struct SectionGeometry {
    pub content_width_pt: f64,
    pub content_height_pt: f64,
    pub columns: usize,
}

impl Default for SectionGeometry {
    fn default() -> Self {
        Self {
            content_width_pt: DEFAULT_PAGE_WIDTH_PT - 2.0 * DEFAULT_MARGIN_LR_PT,
            content_height_pt: DEFAULT_PAGE_HEIGHT_PT - 2.0 * DEFAULT_MARGIN_TB_PT,
            columns: 1,
        }
    }
}

impl SectionGeometry {
    pub fn page_capacity_pt(self) -> f64 {
        (self.content_height_pt * self.columns.max(1) as f64).max(120.0)
    }

    pub fn column_width_pt(self) -> f64 {
        (self.content_width_pt / self.columns.max(1) as f64).max(72.0)
    }
}

pub fn extract_section_geometry(
    sect_pr: Node<'_, '_>,
    fallback: SectionGeometry,
) -> SectionGeometry {
    let mut pg_w = DEFAULT_PAGE_WIDTH_PT;
    let mut pg_h = DEFAULT_PAGE_HEIGHT_PT;
    if let Some(pg_sz) = child(sect_pr, "pgSz") {
        if let Some(w) = parse_i64(attr(pg_sz, "w")).filter(|&v| v >= 1440) {
            pg_w = w as f64 / 20.0;
        }
        if let Some(h) = parse_i64(attr(pg_sz, "h")).filter(|&v| v >= 1440) {
            pg_h = h as f64 / 20.0;
        }
    }
    let mut mar_l = DEFAULT_MARGIN_LR_PT;
    let mut mar_r = DEFAULT_MARGIN_LR_PT;
    let mut mar_t = DEFAULT_MARGIN_TB_PT;
    let mut mar_b = DEFAULT_MARGIN_TB_PT;
    if let Some(pg_mar) = child(sect_pr, "pgMar") {
        if let Some(v) = parse_i64(attr(pg_mar, "left")) {
            mar_l = v.unsigned_abs() as f64 / 20.0;
        }
        if let Some(v) = parse_i64(attr(pg_mar, "right")) {
            mar_r = v.unsigned_abs() as f64 / 20.0;
        }
        if let Some(v) = parse_i64(attr(pg_mar, "top")) {
            mar_t = v.unsigned_abs() as f64 / 20.0;
        }
        if let Some(v) = parse_i64(attr(pg_mar, "bottom")) {
            mar_b = v.unsigned_abs() as f64 / 20.0;
        }
    }
    let mut columns = 1usize;
    if let Some(cols) = child(sect_pr, "cols") {
        if let Some(c) = parse_i64(attr(cols, "num")).filter(|&v| (1..=12).contains(&v)) {
            columns = c as usize;
        }
    }
    let mut content_w = pg_w - mar_l - mar_r;
    let mut content_h = pg_h - mar_t - mar_b;
    if content_w < 72.0 {
        content_w = fallback.content_width_pt;
    }
    if content_h < 120.0 {
        content_h = fallback.content_height_pt;
    }
    SectionGeometry {
        content_width_pt: content_w,
        content_height_pt: content_h,
        columns,
    }
}

pub fn extract_section_geometries(body: Node<'_, '_>) -> Vec<SectionGeometry> {
    let mut out = Vec::new();
    let mut last = SectionGeometry::default();
    for sect in body.descendants().filter(|&n| is_word(n, "sectPr")) {
        last = extract_section_geometry(sect, last);
        out.push(last);
    }
    if out.is_empty() {
        out.push(last);
    }
    out
}

pub fn is_sect_pr_continuous(sect_pr: Node<'_, '_>) -> bool {
    child(sect_pr, "type")
        .and_then(|n| attr(n, "val"))
        .is_some_and(|v| v.trim() == "continuous")
}

#[derive(Debug, Clone, Default)]
pub struct SpacingSpec {
    pub before_pt: Option<f64>,
    pub after_pt: Option<f64>,
    pub line: Option<i64>,
    pub line_rule: Option<String>,
}

fn parse_spacing(p_pr: Node<'_, '_>) -> Option<SpacingSpec> {
    let sp = child(p_pr, "spacing")?;
    Some(SpacingSpec {
        before_pt: parse_i64(attr(sp, "before")).map(|v| v.unsigned_abs() as f64 / 20.0),
        after_pt: parse_i64(attr(sp, "after")).map(|v| v.unsigned_abs() as f64 / 20.0),
        line: parse_i64(attr(sp, "line")),
        line_rule: attr(sp, "lineRule").map(str::to_owned),
    })
}

fn parse_font_sz_pt(r_pr: Node<'_, '_>) -> Option<f64> {
    let sz = child(r_pr, "sz").or_else(|| child(r_pr, "szCs"))?;
    let half = parse_i64(attr(sz, "val"))?;
    if (2..=400).contains(&half) {
        Some(half as f64 / 2.0)
    } else {
        None
    }
}

#[derive(Debug, Default)]
pub struct PaginationStyles {
    pub default_sz_pt: f64,
    pub default_spacing: SpacingSpec,
    based_on: HashMap<String, String>,
    own_pbb: HashMap<String, bool>,
    own_sz: HashMap<String, f64>,
    own_spacing: HashMap<String, SpacingSpec>,
}

impl PaginationStyles {
    pub fn parse(styles_xml: Option<&str>) -> Self {
        let mut out = Self {
            default_sz_pt: 10.5,
            ..Default::default()
        };
        let Some(xml) = styles_xml else {
            return out;
        };
        let Ok(doc) = crate::xml::parse(xml) else {
            return out;
        };
        let root = doc.root_element();
        if let Some(defs) = child(root, "docDefaults") {
            if let Some(r_pr) = child(defs, "rPrDefault").and_then(|n| child(n, "rPr")) {
                if let Some(sz) = parse_font_sz_pt(r_pr) {
                    out.default_sz_pt = sz;
                }
            }
            if let Some(p_pr) = child(defs, "pPrDefault").and_then(|n| child(n, "pPr")) {
                if let Some(sp) = parse_spacing(p_pr) {
                    out.default_spacing = sp;
                }
            }
        }
        for style in root.children().filter(|&n| is_word(n, "style")) {
            let Some(sid) = attr(style, "styleId").filter(|s| !s.is_empty()) else {
                continue;
            };
            if let Some(parent) = child(style, "basedOn")
                .and_then(|n| attr(n, "val"))
                .filter(|s| !s.is_empty())
            {
                out.based_on.insert(sid.to_owned(), parent.to_owned());
            }
            if let Some(p_pr) = child(style, "pPr") {
                if let Some(pbb) = child(p_pr, "pageBreakBefore") {
                    out.own_pbb.insert(sid.to_owned(), ooxml_bool_on(pbb));
                }
                if let Some(sp) = parse_spacing(p_pr) {
                    out.own_spacing.insert(sid.to_owned(), sp);
                }
            }
            if let Some(r_pr) = child(style, "rPr") {
                if let Some(sz) = parse_font_sz_pt(r_pr) {
                    out.own_sz.insert(sid.to_owned(), sz);
                }
            }
        }
        out
    }

    fn style_id_of<'a>(p: Node<'a, '_>) -> Option<&'a str> {
        child(p, "pPr")
            .and_then(|n| child(n, "pStyle"))
            .and_then(|n| attr(n, "val"))
    }

    pub fn style_page_break_before(&self, style_id: Option<&str>) -> bool {
        let mut cur = style_id;
        let mut seen = HashSet::new();
        while let Some(id) = cur {
            if !seen.insert(id) {
                break;
            }
            if let Some(&val) = self.own_pbb.get(id) {
                return val;
            }
            cur = self.based_on.get(id).map(String::as_str);
        }
        false
    }

    pub fn paragraph_page_break_before(&self, p: Node<'_, '_>) -> bool {
        if let Some(pbb) = child(p, "pPr").and_then(|n| child(n, "pageBreakBefore")) {
            return ooxml_bool_on(pbb);
        }
        self.style_page_break_before(Self::style_id_of(p))
    }

    pub fn style_font_size_pt(&self, style_id: Option<&str>) -> f64 {
        let mut cur = style_id;
        let mut seen = HashSet::new();
        while let Some(id) = cur {
            if !seen.insert(id) {
                break;
            }
            if let Some(&sz) = self.own_sz.get(id) {
                return sz;
            }
            cur = self.based_on.get(id).map(String::as_str);
        }
        self.default_sz_pt
    }

    pub fn style_spacing(&self, style_id: Option<&str>) -> SpacingSpec {
        let mut chain: Vec<&SpacingSpec> = Vec::new();
        let mut cur = style_id;
        let mut seen = HashSet::new();
        while let Some(id) = cur {
            if !seen.insert(id) {
                break;
            }
            if let Some(sp) = self.own_spacing.get(id) {
                chain.push(sp);
            }
            cur = self.based_on.get(id).map(String::as_str);
        }
        chain.push(&self.default_spacing);
        SpacingSpec {
            before_pt: chain.iter().find_map(|s| s.before_pt),
            after_pt: chain.iter().find_map(|s| s.after_pt),
            line: chain.iter().find_map(|s| s.line),
            line_rule: chain.iter().find_map(|s| s.line_rule.clone()),
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ParagraphBreakInfo {
    pub page_break_before: bool,
    pub lrpb_before: bool,
    pub lrpb_after: usize,
    pub br_before: usize,
    pub br_after: usize,
    pub has_lrpb: bool,
    pub has_visible_content: bool,
}

pub fn analyze_paragraph_breaks(p: Node<'_, '_>, styles: &PaginationStyles) -> ParagraphBreakInfo {
    let pbb = styles.paragraph_page_break_before(p);
    let mut seen_content = false;
    let mut lrpb_before = false;
    let mut lrpb_after = 0usize;
    let mut br_before = 0usize;
    let mut br_after = 0usize;

    let mut stack: Vec<Node<'_, '_>> = p.children().collect();
    stack.reverse();
    while let Some(node) = stack.pop() {
        if !node.is_element() || is_skip_subtree(node) || is_word(node, "pPr") {
            continue;
        }
        if is_word(node, "lastRenderedPageBreak") {
            if !seen_content {
                lrpb_before = true;
            } else {
                lrpb_after += 1;
            }
            continue;
        }
        if is_word(node, "br") {
            if attr(node, "type") == Some("page") {
                if !seen_content {
                    br_before += 1;
                } else {
                    br_after += 1;
                }
            }
            continue;
        }
        if is_content_node(node) {
            if is_word(node, "t") {
                if node.text().is_some_and(|t| !t.trim().is_empty()) {
                    seen_content = true;
                }
            } else {
                seen_content = true;
            }
        }
        let mut children: Vec<_> = node.children().collect();
        children.reverse();
        stack.extend(children);
    }

    if !seen_content && br_before > 0 {
        br_after += br_before;
        br_before = 0;
    }

    ParagraphBreakInfo {
        page_break_before: pbb,
        lrpb_before,
        lrpb_after,
        br_before,
        br_after,
        has_lrpb: lrpb_before || lrpb_after > 0,
        has_visible_content: seen_content,
    }
}

fn count_cell_breaks(tc: Node<'_, '_>) -> (usize, usize) {
    let mut lrpb = 0usize;
    let mut br_page = 0usize;
    let mut stack: Vec<Node<'_, '_>> = tc.children().collect();
    stack.reverse();
    while let Some(node) = stack.pop() {
        if !node.is_element() || is_skip_subtree(node) {
            continue;
        }
        if is_word(node, "lastRenderedPageBreak") {
            lrpb += 1;
            continue;
        }
        if is_word(node, "br") && attr(node, "type") == Some("page") {
            br_page += 1;
            continue;
        }
        let mut children: Vec<_> = node.children().collect();
        children.reverse();
        stack.extend(children);
    }
    (lrpb, br_page)
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TableBreakInfo {
    pub leading_lrpb: bool,
    pub leading_br: bool,
    pub spanned_breaks: usize,
    pub has_lrpb: bool,
}

pub fn analyze_table_breaks(tbl: Node<'_, '_>) -> TableBreakInfo {
    let mut leading_lrpb = false;
    let mut leading_br = false;
    let mut spanned = 0usize;
    let mut has_lrpb = false;

    for (row_idx, tr) in tbl.children().filter(|&n| is_word(n, "tr")).enumerate() {
        let mut row_lrpb = 0usize;
        let mut row_br = 0usize;
        for tc in tr.children().filter(|&n| is_word(n, "tc")) {
            let (c_lrpb, c_br) = count_cell_breaks(tc);
            row_lrpb = row_lrpb.max(c_lrpb);
            row_br = row_br.max(c_br);
        }
        if row_lrpb > 0 {
            has_lrpb = true;
        }
        if row_idx == 0 {
            if row_lrpb > 0 {
                leading_lrpb = true;
                spanned += row_lrpb - 1;
            } else if row_br > 0 {
                leading_br = true;
                spanned += row_br - 1;
            }
        } else {
            spanned += row_lrpb.max(row_br);
        }
    }

    TableBreakInfo {
        leading_lrpb,
        leading_br,
        spanned_breaks: spanned,
        has_lrpb,
    }
}

pub fn visual_text_width_pt(text: &str, sz_pt: f64) -> f64 {
    let ascii_w = sz_pt * 0.55;
    let mut total = 0.0;
    for ch in text.chars() {
        if ch == '\t' {
            total += sz_pt * 2.0;
        } else if (ch as u32) > 127 {
            total += sz_pt;
        } else {
            total += ascii_w;
        }
    }
    total
}

pub fn estimate_paragraph_height_pt(
    p: Node<'_, '_>,
    styles: &PaginationStyles,
    geom: SectionGeometry,
    width_override_pt: Option<f64>,
) -> f64 {
    let col_w = width_override_pt
        .unwrap_or_else(|| geom.column_width_pt())
        .max(36.0);
    let p_pr = child(p, "pPr");
    let style_id = p_pr
        .and_then(|n| child(n, "pStyle"))
        .and_then(|n| attr(n, "val"));

    let base_sz = styles.style_font_size_pt(style_id);
    let style_sp = styles.style_spacing(style_id);
    let own_sp = p_pr.and_then(parse_spacing);

    let before_pt = own_sp
        .as_ref()
        .and_then(|s| s.before_pt)
        .or(style_sp.before_pt)
        .unwrap_or(0.0);
    let after_pt = own_sp
        .as_ref()
        .and_then(|s| s.after_pt)
        .or(style_sp.after_pt)
        .unwrap_or(0.0);
    let line_val = own_sp
        .as_ref()
        .and_then(|s| s.line)
        .or(style_sp.line);
    let line_rule = own_sp
        .as_ref()
        .and_then(|s| s.line_rule.as_deref())
        .or(style_sp.line_rule.as_deref());

    let mut max_sz = base_sz;
    let mut line_widths: Vec<f64> = vec![0.0];
    let mut img_h_pt = 0.0;
    let mut has_formula = false;
    let mut has_any_text = false;

    let mut stack: Vec<(Node<'_, '_>, f64)> = p
        .children()
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .map(|n| (n, base_sz))
        .collect();
    while let Some((node, mut run_sz)) = stack.pop() {
        if !node.is_element() || is_skip_subtree(node) || is_word(node, "pPr") {
            continue;
        }
        if is_word(node, "r") {
            if let Some(r_pr) = child(node, "rPr") {
                if let Some(v) = child(r_pr, "vanish") {
                    if ooxml_bool_on(v) {
                        continue;
                    }
                }
                if let Some(r_sz) = parse_font_sz_pt(r_pr) {
                    run_sz = r_sz;
                    if run_sz > max_sz {
                        max_sz = run_sz;
                    }
                }
            }
        } else if is_word(node, "t") {
            if let Some(t) = node.text().filter(|s| !s.is_empty()) {
                has_any_text = true;
                *line_widths.last_mut().unwrap() += visual_text_width_pt(t, run_sz);
            }
        } else if is_word(node, "tab") {
            *line_widths.last_mut().unwrap() += run_sz * 2.0;
        } else if is_word(node, "cr")
            || (is_word(node, "br") && !matches!(attr(node, "type"), Some("page" | "column")))
        {
            line_widths.push(0.0);
        } else if is_wp_extent(node) {
            if let Some(cy) = parse_i64(node.attribute("cy")).filter(|&v| v > 0) {
                img_h_pt += (cy as f64 / 12700.0).min(geom.content_height_pt);
            }
        } else if is_math_node(node) {
            has_formula = true;
            *line_widths.last_mut().unwrap() += run_sz * 6.0;
            continue;
        }
        let mut children: Vec<_> = node.children().collect();
        children.reverse();
        for c in children {
            stack.push((c, run_sz));
        }
    }

    let mut total_lines = 0usize;
    for lw in &line_widths {
        total_lines += if *lw > 0.0 {
            (lw / col_w).ceil().max(1.0) as usize
        } else {
            1
        };
    }
    if !has_any_text && !has_formula && img_h_pt <= 0.0 {
        total_lines = 1;
    }

    let mut line_h = if let Some(lv) = line_val.filter(|&v| v > 0) {
        if matches!(line_rule, Some("exact" | "atLeast")) {
            (lv as f64 / 20.0).max(max_sz)
        } else {
            (max_sz * 1.28 * (lv as f64 / 240.0)).max(max_sz * 1.15)
        }
    } else {
        max_sz * 1.45
    };
    if has_formula {
        line_h = line_h.max(max_sz * 1.9);
    }

    let body_h = (total_lines as f64 * line_h).max(img_h_pt);
    (before_pt + after_pt + body_h).max(4.0)
}

pub fn estimate_table_height_pt(
    tbl: Node<'_, '_>,
    styles: &PaginationStyles,
    geom: SectionGeometry,
) -> f64 {
    let mut col_widths = Vec::new();
    if let Some(grid) = child(tbl, "tblGrid") {
        for col in grid.children().filter(|&n| is_word(n, "gridCol")) {
            if let Some(w) = parse_i64(attr(col, "w")).filter(|&v| v > 0) {
                col_widths.push(w as f64 / 20.0);
            }
        }
    }
    let mut total_h = 0.0;
    for tr in tbl.children().filter(|&n| is_word(n, "tr")) {
        let explicit_h = child(tr, "trPr")
            .and_then(|n| child(n, "trHeight"))
            .and_then(|n| parse_i64(attr(n, "val")))
            .filter(|&v| v > 0)
            .map_or(0.0, |v| (v as f64 / 20.0).min(geom.content_height_pt));
        let tcs: Vec<_> = tr.children().filter(|&n| is_word(n, "tc")).collect();
        let fallback_col_w = geom.column_width_pt() / tcs.len().max(1) as f64;
        let mut max_cell_h = 16.0f64;
        for (ci, tc) in tcs.into_iter().enumerate() {
            let cw = (col_widths.get(ci).copied().unwrap_or(fallback_col_w) - 8.0).max(36.0);
            let mut cell_h = 0.0;
            for c in tc.children() {
                if is_word(c, "p") {
                    cell_h += estimate_paragraph_height_pt(c, styles, geom, Some(cw));
                } else if is_word(c, "tbl") {
                    cell_h += estimate_table_height_pt(c, styles, geom);
                }
            }
            max_cell_h = max_cell_h.max(cell_h + 6.0);
        }
        total_h += explicit_h.max(max_cell_h);
    }
    total_h.max(16.0)
}

pub fn estimate_sdt_height_pt(
    sdt: Node<'_, '_>,
    styles: &PaginationStyles,
    geom: SectionGeometry,
) -> f64 {
    let mut total = 0.0;
    for p in sdt.descendants().filter(|&n| is_word(n, "p")) {
        total += estimate_paragraph_height_pt(p, styles, geom, None);
    }
    total.max(16.0)
}

pub struct TrackedPageSlot<B> {
    pub blocks: Vec<B>,
    pub block_heights: Vec<f64>,
    pub geometry: SectionGeometry,
    pub section_starts: Vec<usize>,
}

fn allocate_pages_to_segments(
    seg_heights: &[f64],
    seg_caps: &[f64],
    target_total_pages: usize,
) -> Vec<usize> {
    let n = seg_heights.len();
    if n == 0 {
        return vec![];
    }
    if target_total_pages <= n {
        return vec![1; n];
    }
    let rem = target_total_pages - n;
    let overflows: Vec<f64> = seg_heights
        .iter()
        .zip(seg_caps.iter())
        .map(|(&h, &cap)| (h / cap.max(120.0) - 1.0).max(0.0))
        .collect();
    let total_overflow: f64 = overflows.iter().sum();
    let (weights, total_w) = if total_overflow > 0.0 {
        (overflows, total_overflow)
    } else {
        let w: Vec<f64> = seg_heights
            .iter()
            .zip(seg_caps.iter())
            .map(|(&h, &cap)| (h / cap.max(120.0)).max(1.0))
            .collect();
        let sum: f64 = w.iter().sum();
        (w, sum)
    };
    let raw: Vec<f64> = weights.iter().map(|&w| rem as f64 * (w / total_w)).collect();
    let mut extras: Vec<usize> = raw.iter().map(|&x| x as usize).collect();
    let leftover = rem.saturating_sub(extras.iter().sum::<usize>());
    if leftover > 0 {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            let fa = raw[a] - extras[a] as f64;
            let fb = raw[b] - extras[b] as f64;
            fb.total_cmp(&fa).then_with(|| a.cmp(&b))
        });
        for idx in order.into_iter().take(leftover) {
            extras[idx] += 1;
        }
    }
    extras.into_iter().map(|e| 1 + e).collect()
}

/// Tier 2 calibration: only runs when no soft page breaks were found and page count
/// falls short of metadata or geometry estimate. Never modifies block contents.
pub fn calibrate_pages_tier2<B>(
    slots: Vec<TrackedPageSlot<B>>,
    meta_pages: Option<usize>,
    has_soft_page_breaks: bool,
) -> (Vec<Vec<B>>, BTreeMap<usize, usize>) {
    if slots.is_empty() {
        return (vec![vec![]], BTreeMap::new());
    }

    let identity = |slots: Vec<TrackedPageSlot<B>>| {
        let mut sec_map = BTreeMap::new();
        let mut pages = Vec::with_capacity(slots.len());
        for (idx, slot) in slots.into_iter().enumerate() {
            for sec_ord in slot.section_starts {
                sec_map.insert(sec_ord, idx);
            }
            pages.push(slot.blocks);
        }
        (pages, sec_map)
    };

    if has_soft_page_breaks {
        return identity(slots);
    }

    let seg_heights: Vec<f64> = slots
        .iter()
        .map(|s| s.block_heights.iter().sum::<f64>())
        .collect();
    let seg_caps: Vec<f64> = slots
        .iter()
        .map(|s| s.geometry.page_capacity_pt())
        .collect();
    let raw_est_pages: usize = seg_heights
        .iter()
        .zip(seg_caps.iter())
        .map(|(&h, &cap)| {
            if h > 0.0 {
                (h / cap).ceil().max(1.0) as usize
            } else {
                1
            }
        })
        .sum();

    let mut target_pages: Option<usize> = None;
    if let Some(mp) = meta_pages.filter(|&m| m > slots.len()) {
        if raw_est_pages > (mp * 4).max(mp + 30) {
            target_pages = Some(raw_est_pages);
        } else {
            target_pages = Some(mp);
        }
    } else if meta_pages.is_none()
        && raw_est_pages > slots.len()
        && raw_est_pages >= 2
        && seg_heights
            .iter()
            .zip(seg_caps.iter())
            .any(|(&h, &cap)| h > cap * 1.35)
    {
        target_pages = Some(raw_est_pages);
    }

    let Some(target) = target_pages.filter(|&t| t > slots.len()) else {
        return identity(slots);
    };

    let allocations = allocate_pages_to_segments(&seg_heights, &seg_caps, target);
    let mut new_pages: Vec<Vec<B>> = Vec::with_capacity(target);
    let mut sec_map = BTreeMap::new();

    for ((slot, n_pages), total_h) in slots
        .into_iter()
        .zip(allocations.into_iter())
        .zip(seg_heights.into_iter())
    {
        let start_page_idx = new_pages.len();
        for sec_ord in slot.section_starts {
            sec_map.insert(sec_ord, start_page_idx);
        }
        if n_pages <= 1 || slot.blocks.is_empty() || total_h <= 0.0 {
            new_pages.push(slot.blocks);
            for _ in 1..n_pages {
                new_pages.push(Vec::new());
            }
            continue;
        }
        let mut buckets: Vec<Vec<B>> = (0..n_pages).map(|_| Vec::new()).collect();
        let mut acc = 0.0;
        for (block, bh) in slot.blocks.into_iter().zip(slot.block_heights.into_iter()) {
            let p_offset = (((acc / total_h) * n_pages as f64) as usize).min(n_pages - 1);
            buckets[p_offset].push(block);
            acc += bh;
        }
        new_pages.extend(buckets);
    }

    (new_pages, sec_map)
}
