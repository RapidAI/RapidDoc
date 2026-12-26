//! 旧_render_styled_cell：给定稳定来源角色的单元格片段渲染；不代替整表自动角色分类。
pub mod clusters;
pub mod lanes;
pub mod materialization;
pub mod preparation;
use super::{table_native_multiline::spatial, table_native_text};
use crate::legacy_page::{invalid, limit, validate_tree, Work};
use rapiddoc_core::Error;
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap};

#[derive(Clone, Copy)]
pub(super) enum SourceMap<'a> {
    Json(&'a Value),
    Indexed(&'a HashMap<i64, &'a Value>),
}

impl<'a> SourceMap<'a> {
    pub(super) fn get(&self, source: Option<i64>) -> Option<&'a Value> {
        let id = source?;
        match self {
            Self::Json(map) => map.as_object()?.get(&id.to_string()),
            Self::Indexed(map) => map.get(&id).copied(),
        }
    }
    fn validate_object(&self) -> Result<(), Error> {
        match self {
            Self::Json(v) if !v.is_null() && !v.is_object() => Err(invalid()),
            _ => Ok(()),
        }
    }
}

pub(super) fn build_side_index(map: &Value) -> HashMap<i64, &Value> {
    let Some(obj) = map.as_object() else {
        return HashMap::new();
    };
    let mut index = HashMap::with_capacity(obj.len());
    for (k, v) in obj {
        if let Ok(id) = k.parse::<i64>() {
            index.insert(id, v);
        }
    }
    index
}

pub(super) fn cell_side_map_by_glyphs(
    map: &Value,
    index: &HashMap<i64, &Value>,
    glyphs: &[Value],
) -> Value {
    if !crate::legacy_page::budget::current().host || !map.is_object() {
        return map.clone();
    }
    let mut selected = serde_json::Map::with_capacity(glyphs.len());
    for g in glyphs {
        if let Some(id) = g["source_index"].as_i64() {
            if let Some(&value) = index.get(&id) {
                selected.insert(id.to_string(), value.clone());
            }
        }
    }
    Value::Object(selected)
}

pub(super) fn cell_side_map_indexed(
    map: &Value,
    index: &HashMap<i64, &Value>,
    chars: &[Value],
) -> Value {
    if !crate::legacy_page::budget::current().host || !map.is_object() {
        return map.clone();
    }
    let mut selected = serde_json::Map::with_capacity(chars.len());
    for c in chars {
        if let Some(id) = c["char_idx"]
            .as_i64()
            .or_else(|| c["char_idx"].as_bool().map(i64::from))
        {
            if let Some(&value) = index.get(&id) {
                selected.insert(id.to_string(), value.clone());
            }
        }
    }
    Value::Object(selected)
}
fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}
pub(super) fn numeric(v: Option<&Value>) -> Option<f64> {
    let v = v?;
    let number = if let Some(b) = v.as_bool() {
        f64::from(u8::from(b))
    } else if let Some(n) = v.as_f64() {
        n
    } else {
        table_native_text::numeric_string(v.as_str()?)
            .ok()
            .flatten()?
            .parse()
            .ok()?
    };
    number.is_finite().then_some(number)
}
fn flag(c: &Value) -> u64 {
    const MASK: u64 = (1 << 19) - 1;
    let v = &c["font"]["flags"];
    if let Some(n) = v.as_i64() {
        return n as u64 & MASK;
    }
    if let Some(n) = v.as_u64() {
        return n & MASK;
    }
    if let Some(b) = v.as_bool() {
        return u64::from(b);
    }
    if let Some(n) = v.as_f64() {
        return n.trunc().rem_euclid((MASK + 1) as f64) as u64;
    }
    let Some(text) = v
        .as_str()
        .and_then(|s| table_native_text::numeric_string(s).ok().flatten())
    else {
        return 0;
    };
    let (negative, digits) = if let Some(s) = text.strip_prefix('-') {
        (true, s)
    } else {
        (false, text.strip_prefix('+').unwrap_or(&text))
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return 0;
    }
    let mut n = 0u64;
    for b in digits.bytes() {
        n = (n * 10 + u64::from(b - b'0')) & MASK;
    }
    if negative { n.wrapping_neg() & MASK } else { n }
}
pub(super) fn font_styles(c: &Value) -> (bool, bool) {
    let raw = spatial::raw_string(c["font"].get("name"), true);
    let bytes = raw.as_bytes();
    let raw =
        if bytes.len() >= 7 && bytes[..6].iter().all(u8::is_ascii_uppercase) && bytes[6] == b'+' {
            &raw[7..]
        } else {
            &raw
        };
    // Python re.IGNORECASE 对ASCII字母还接受这四个Unicode变体，不做全串NFKC。
    let mut name = String::with_capacity(raw.len());
    for c in raw.chars() {
        match c {
            'İ' | 'ı' => name.push('i'),
            'ſ' => name.push('s'),
            'K' => name.push('k'),
            _ => name.extend(c.to_lowercase()),
        }
    }
    let terminal = name.strip_suffix('\n').unwrap_or(&name);
    let suffix = terminal.rsplit(['-', '_', ',']).next().unwrap();
    let marker = matches!(
        suffix,
        "bd" | "bi" | "bdmt" | "bimt" | "w6" | "w7" | "w8" | "w9"
    ) || terminal.ends_with("gbi");
    let bold = flag(c) & (1 << 18) != 0
        || numeric(c["font"].get("weight")).is_some_and(|w| w >= 600.)
        || ["bold", "demi", "black", "heavy"]
            .iter()
            .any(|s| name.contains(s))
        || marker;
    let italic_name = ["italic", "oblique", "slant"]
        .iter()
        .any(|marker| name.contains(marker))
        || raw.as_bytes().windows(4).enumerate().any(|(i, part)| {
            let before = i.checked_sub(1).map(|j| raw.as_bytes()[j]);
            let after = raw.as_bytes().get(i + 4);
            !after.is_some_and(u8::is_ascii_lowercase)
                && (part.eq_ignore_ascii_case(b"ital")
                    && !before.is_some_and(|b| b.is_ascii_alphabetic())
                    || part == b"Ital" && before.is_some_and(|b| b.is_ascii_lowercase()))
        });
    (bold, flag(c) & (1 << 6) != 0 || italic_name)
}
fn source_value(map: &Value, source: Option<i64>) -> Option<&Value> {
    map.as_object()?.get(&source?.to_string())
}
fn internal_style_contrast(glyphs: &[Value], chars: SourceMap<'_>) -> bool {
    use rapiddoc_native::text_boundary::python_alnum;

    let mut qualified = BTreeSet::new();
    let mut cjk_styles = BTreeSet::new();
    let mut bold_line = false;
    for row in glyphs.chunk_by(|a, b| a["visual_row"] == b["visual_row"]) {
        let style = |g: &Value| chars.get(g["source_index"].as_i64()).map(font_styles);
        let mut line_styles = BTreeSet::new();
        let mut line_total = 0;
        for run in row.chunk_by(|a, b| style(a) == style(b)) {
            let run_style = style(&run[0]);
            let mut count = 0;
            for glyph in run {
                let text = glyph["text"].as_str().unwrap_or_default();
                if let Some(style) = run_style {
                    if text
                        .chars()
                        .any(|ch| (0x3400..=0x9fff).contains(&(ch as u32)))
                    {
                        cjk_styles.insert(style);
                    }
                }
                count += text.chars().filter(|&ch| python_alnum(ch)).count();
            }
            if count > 0 {
                line_styles.insert(run_style);
                line_total += count;
            }
            if count >= 2 {
                if let Some(style) = run_style {
                    qualified.insert(style);
                }
            }
        }
        bold_line |= line_total >= 2 && line_styles == BTreeSet::from([Some((true, false))]);
    }
    qualified.len() >= 2
        && (cjk_styles.is_empty()
            || cjk_styles.iter().any(|(bold, _)| *bold)
            || qualified != BTreeSet::from([(false, false), (true, false)])
            || bold_line)
}

fn flush(parts: &mut String, role: &str, styles: (bool, bool), output: &mut String) {
    if parts.is_empty() {
        return;
    }
    let mut text = escape(parts);
    if styles.1 {
        text = format!("<i>{text}</i>");
    }
    if styles.0 {
        text = format!("<b>{text}</b>");
    }
    match role {
        "sup" => output.push_str(&format!("<sup>{text}</sup>")),
        "sub" => output.push_str(&format!("<sub>{text}</sub>")),
        _ => output.push_str(&text),
    }
    parts.clear();
}
pub fn refine_tokens(v: &Value) -> Result<Value, Error> {
    validate_tree(v)?;
    rapiddoc_native::script_geometry::refine::refine(v)
}
pub fn classify_runs(v: &Value) -> Result<Value, Error> {
    validate_tree(v)?;
    rapiddoc_native::script_geometry::refine::classify_runs(v)
}
pub fn classify_line(v: &Value) -> Result<Value, Error> {
    validate_tree(v)?;
    rapiddoc_native::script_geometry::refine::classify_line(v)
}
pub fn fraction_sources(v: &Value) -> Result<Value, Error> {
    validate_tree(v)?;
    rapiddoc_native::script_geometry::refine::fraction_members(v)
}
pub fn classify_geometry(v: &Value) -> Result<Value, Error> {
    validate_tree(v)?;
    rapiddoc_native::script_geometry::classify(v)
}
pub fn numeric_indices(v: &Value) -> Result<Value, Error> {
    validate_tree(v)?;
    rapiddoc_native::script_geometry::numeric_indices(v)
}
pub fn render_cell(v: &Value) -> Result<String, Error> {
    validate_tree(v)?;
    render_cell_with_work(v, &mut Work(0))
}
fn render_cell_with_work(v: &Value, work: &mut Work) -> Result<String, Error> {
    render_cell_parts_with_work(
        CellRender {
            cell: &v["cell"],
            glyphs: &v["glyphs"],
            median_height: &v["median_height"],
            chars: SourceMap::Json(&v["chars_by_source"]),
            roles: &v["roles"],
            tight: SourceMap::Json(&v["tight_bboxes"]),
            origins: SourceMap::Json(&v["origins"]),
            preserve: v.get("preserve_font_styles"),
            possible: v.get("possible_space_indices"),
        },
        work,
    )
}
// Borrow page-wide maps; materializing a JSON request for each cell deep-copies
// every unrelated character. The public JSON adapter and validation stay intact.
struct CellRender<'a> {
    cell: &'a Value,
    glyphs: &'a Value,
    median_height: &'a Value,
    chars: SourceMap<'a>,
    roles: &'a Value,
    tight: SourceMap<'a>,
    origins: SourceMap<'a>,
    preserve: Option<&'a Value>,
    possible: Option<&'a Value>,
}
fn render_cell_parts_with_work(v: CellRender<'_>, work: &mut Work) -> Result<String, Error> {
    let glyphs = v
        .glyphs
        .as_array()
        .filter(|g| g.len() <= rapiddoc_core::resources::limit(1500))
        .ok_or_else(limit)?;
    let content = v.cell["content"].as_str().ok_or_else(invalid)?;
    let preserve = match v.preserve {
        None => false,
        Some(b) => b.as_bool().ok_or_else(invalid)?,
    };
    let parts = table_native_text::cell_parts_with_visual_lines(
        &json!({"glyphs":glyphs,"median_height":v.median_height,"cell_bbox":v.cell["bbox"]}),
        work,
        preserve,
    )?;
    if parts["text"].as_str() != Some(content) {
        let escaped = escape(content);
        if escaped.len() > rapiddoc_core::resources::limit(4_000_000) {
            return Err(limit());
        }
        return Ok(escaped);
    }
    let chars = v.chars;
    let roles = v.roles;
    chars.validate_object()?;
    v.tight.validate_object()?;
    v.origins.validate_object()?;
    if !roles.is_null() && !roles.is_object() {
        return Err(invalid());
    }
    let possible = match v.possible {
        None | Some(Value::Null) => None,
        Some(a) => Some(
            a.as_array()
                .filter(|a| a.len() <= rapiddoc_core::resources::limit(20000))
                .ok_or_else(limit)?
                .iter()
                .map(|n| n.as_i64().ok_or_else(invalid))
                .collect::<Result<BTreeSet<_>, _>>()?,
        ),
    };
    let (mut output, mut active_parts) = (String::new(), String::new());
    let mut active_role = "body";
    let mut active_styles = (false, false);
    let mut previous = None;
    let parts_list = parts["parts"].as_array().ok_or_else(invalid)?;
    let mut breaks = BTreeSet::new();
    if let Some(starts) = parts["line_starts"].as_array() {
        use rapiddoc_native::text_boundary::python_alnum;
        let mut previous_line_style = None;
        let mut starts = starts
            .iter()
            .filter_map(Value::as_u64)
            .map(|index| index as usize)
            .peekable();
        while let Some(start) = starts.next() {
            let end = starts.peek().copied().unwrap_or(parts_list.len());
            let mut count = 0;
            let mut styles = BTreeSet::new();
            for part in &parts_list[start..end] {
                let alnum = part[0]
                    .as_str()
                    .unwrap_or_default()
                    .chars()
                    .filter(|&ch| python_alnum(ch))
                    .count();
                if alnum > 0 {
                    styles.insert(chars.get(part[1].as_i64()).map(font_styles));
                    count += alnum;
                }
            }
            let style = if count >= 2 && styles.len() == 1 {
                styles.first().copied().flatten()
            } else {
                None
            };
            if previous_line_style.is_some() && style.is_some() && previous_line_style != style {
                // A separator emitted for a visual boundary is the final part of the preceding line.
                if start > 0 && parts_list[start - 1][1].is_null() {
                    breaks.insert(start - 1);
                }
            }
            previous_line_style = style;
        }
    }
    for (index, part) in parts_list.iter().enumerate() {
        let text = part[0].as_str().ok_or_else(invalid)?;
        if text.is_empty() {
            continue;
        }
        if preserve && part[1].is_null() && text.chars().all(char::is_whitespace) {
            let next = parts_list[index + 1..]
                .iter()
                .find(|next| {
                    next[0].as_str().is_some_and(|value| !value.is_empty()) && next[1].is_i64()
                })
                .and_then(|next| next[1].as_i64());
            let next_role = source_value(roles, next)
                .and_then(Value::as_str)
                .unwrap_or("body");
            let next_style = chars.get(next).map(font_styles).unwrap_or_default();
            if breaks.contains(&index) || (next_role, next_style) != (active_role, active_styles) {
                flush(&mut active_parts, active_role, active_styles, &mut output);
                output.push_str(if breaks.contains(&index) {
                    "<br>"
                } else {
                    text
                });
                previous = None;
                continue;
            }
        }
        let source = part[1].as_i64();
        let role = source_value(roles, source).map_or(Ok("body"), |r| {
            r.as_str()
                .filter(|s| ["body", "sup", "sub"].contains(s))
                .ok_or_else(invalid)
        })?;
        let mut styles = if source.is_none() {
            active_styles
        } else {
            (false, false)
        };
        if preserve {
            if let Some(c) = chars.get(source) {
                styles = font_styles(c);
            }
        }
        if role == "body"
            && active_role == "body"
            && possible
                .as_ref()
                .is_none_or(|set| source.is_some_and(|s| set.contains(&s)))
        {
            if let (Some(left), Some(right)) = (chars.get(previous), chars.get(source)) {
                let l_idx = left["char_idx"]
                    .as_i64()
                    .or_else(|| left["char_idx"].as_bool().map(i64::from));
                let r_idx = right["char_idx"]
                    .as_i64()
                    .or_else(|| right["char_idx"].as_bool().map(i64::from));
                if spatial::tight_with_side(
                    left,
                    v.tight.get(l_idx),
                    v.origins.get(l_idx),
                    right,
                    v.tight.get(r_idx),
                    v.origins.get(r_idx),
                ) {
                    active_parts.push(' ');
                }
            }
        }
        if role != active_role || styles != active_styles {
            flush(&mut active_parts, active_role, active_styles, &mut output);
            active_role = role;
            active_styles = styles;
        }
        active_parts.push_str(text);
        previous = source;
        if output.len() + active_parts.len() > rapiddoc_core::resources::limit(4_000_000) {
            return Err(limit());
        }
    }
    flush(&mut active_parts, active_role, active_styles, &mut output);
    if output.len() > rapiddoc_core::resources::limit(4_000_000) {
        return Err(limit());
    }
    Ok(output)
}
#[cfg(all(test, feature = "migration-tests"))]
mod tests {
    use super::*;
    #[test]
    fn old_styled_cell_html() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../build/migration/table-styled-cell.json");
        let f: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let f = crate::current_python::current("table-styled-cell", f);
        for c in f["cases"].as_array().unwrap() {
            assert_eq!(
                render_cell(&c["request"]).unwrap(),
                c["expected"].as_str().unwrap(),
                "{}",
                c["label"]
            );
        }
        let extra: Value = serde_json::from_slice(
            &std::fs::read(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../build/migration/table-style-metadata.json"),
            )
            .unwrap(),
        )
        .unwrap();
        for c in extra["cases"].as_array().unwrap() {
            assert_eq!(
                render_cell(&c["request"]).unwrap(),
                c["expected"].as_str().unwrap(),
                "{}",
                c["label"]
            );
        }
    }
}
