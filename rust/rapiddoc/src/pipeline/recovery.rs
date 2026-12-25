use serde_json::{json, Value};
use crate::recovery_text::{key, table_rows};

type Bounds = [f64; 4];
type Region<'a> = (Bounds, i64, Option<f64>, Option<&'a str>, Option<&'a str>);

/// Shared recovery policy. Partial OCR supplements the text layer, while a
/// forced OCR pass or page rotation replaces it. Rule layout owns its text.
pub(super) struct TextRecovery {
    pub(super) native: bool,
    pub(super) body: bool,
    rule_layout: bool,
}

impl TextRecovery {
    pub(super) fn new(native: bool, force_ocr: bool, rule_layout: bool) -> Self {
        let native = native && !force_ocr;
        Self { native, body: !native && !rule_layout, rule_layout }
    }

    pub(super) fn finish(&self, model: &mut Value, facts: &Value, scale: f64, w: f64, h: f64) {
        if self.native && !self.rule_layout {
            native_text(model, facts, scale, w, h);
        }
    }
}

fn intersection(line: Bounds, region: Bounds) -> f64 {
    (line[2].min(region[2]) - line[0].max(region[0])).max(0.)
        * (line[3].min(region[3]) - line[1].max(region[1])).max(0.)
}

fn area([l, t, r, b]: Bounds) -> f64 {
    (r - l) * (b - t)
}

fn covered(line: Bounds, region: Bounds) -> bool {
    intersection(line, region) > area(line) * 0.5
}

fn between_text_blocks([left, top, right, bottom]: Bounds, regions: &[Region<'_>]) -> bool {
    let height = bottom - top;
    let mut above = false;
    let mut below = false;
    for &(r, category, _, _, _) in regions {
        if matches!(category, 0 | 1) && right.min(r[2]) - left.max(r[0]) > 0.5 * (right - left) {
            above |= (-height / 2. ..=height).contains(&(top - r[3]));
            below |= (-height / 2. ..=height).contains(&(r[1] - bottom));
            if above && below {
                return true;
            }
        }
    }
    false
}

fn repeats_recognized_text(line: Bounds, text: &str, regions: &[Region<'_>]) -> bool {
    let text = key(text);
    !text.is_empty() && regions.iter().any(|&(r, category, _, existing, _)| {
        category == 15
            && line[2].min(r[2]) - line[0].max(r[0]) > 0.6 * (line[2] - line[0]).min(r[2] - r[0])
            && line[3].min(r[3]) - line[1].max(r[1]) > 0.6 * (line[3] - line[1]).min(r[3] - r[1])
            && existing.is_some_and(|existing| key(existing).contains(&text))
    })
}

fn short_figure_label(text: &str) -> bool {
    let text = text.trim();
    (1..=2).contains(&text.len()) && text.bytes().all(|byte| byte.is_ascii_alphabetic())
}

fn conflicts_with_recognized(line: Bounds, region: Region<'_>) -> bool {
    let (bbox, category, _, content, _) = region;
    if !content.is_some_and(|text| !text.trim().is_empty()) {
        return false;
    }
    let reference_area = match category {
        14 => area(bbox),
        15 => area(bbox).min(area(line)),
        _ => return false,
    };
    reference_area > 0. && intersection(line, bbox) > 0.65 * reference_area
}

fn bounds(value: &Value) -> Option<Bounds> {
    Some([
        value[0].as_f64()?,
        value[1].as_f64()?,
        value[2].as_f64()?,
        value[3].as_f64()?,
    ])
}

fn native_line(line: &Value, scale: f64) -> Option<(Bounds, String)> {
    let chars = line["spans"]
        .as_array()?
        .iter()
        .filter_map(|span| span["chars"].as_array())
        .flatten();
    let visible = chars
        .clone()
        .filter(|c| c["char"].as_str().is_some_and(|s| !s.trim().is_empty()));
    if line["rotation"].as_f64().unwrap_or(0.) != 0. {
        let mut visible = visible.clone();
        let a = bounds(&visible.next()?["bbox"])?;
        let b = bounds(&visible.next_back()?["bbox"])?;
        if (b[0] + b[2] - a[0] - a[2]).abs() <= 2. * (b[1] + b[3] - a[1] - a[3]).abs() {
            return None;
        }
    }
    let text: String = chars.filter_map(|c| c["char"].as_str()).collect();
    // PDFium 的空白和换行字符可能把行框撑到可见文字之外。
    let mut glyph_bounds = visible.map(|c| {
        bounds(&c["bbox"]).filter(|b| b.iter().all(|v| v.is_finite()) && b[0] < b[2] && b[1] < b[3])
    });
    let ink = glyph_bounds.next().flatten().and_then(|first| {
        glyph_bounds.try_fold(first, |a, glyph| {
            let [l, t, r, b] = glyph?;
            Some([a[0].min(l), a[1].min(t), a[2].max(r), a[3].max(b)])
        })
    });
    let b = ink.or_else(|| bounds(&line["bbox"]))?.map(|v| v * scale);
    (!text.trim().is_empty() && b[0] < b[2] && b[1] < b[3]).then_some((b, text))
}

fn poly([l, t, r, b]: Bounds) -> [f64; 8] {
    [l, t, r, t, r, b, l, b]
}

fn regions(dets: &[Value]) -> Vec<Region<'_>> {
    dets.iter().filter_map(region).collect()
}

pub(super) fn region(det: &Value) -> Option<Region<'_>> {
    let p = det["poly"].as_array()?;
    let mut points = p
        .chunks_exact(2)
        .filter_map(|pair| Some((pair[0].as_f64()?, pair[1].as_f64()?)));
    let (x, y) = points.next()?;
    let b = points.fold([x, y, x, y], |[l, t, r, b], (x, y)| {
        [l.min(x), t.min(y), r.max(x), b.max(y)]
    });
    let category = det["category_id"].as_i64()?;
    Some((
        b,
        category,
        det["original_order"].as_f64(),
        det["html"]
            .as_str()
            .filter(|s| !s.is_empty())
            .or(det["latex"].as_str())
            .or_else(|| (category == 15).then(|| det["text"].as_str()).flatten()),
        det["original_label"].as_str(),
    ))
}

fn figure_regions(dets: &[Value], width: f64, height: f64) -> Vec<(usize, Bounds)> {
    let mut figures: Vec<_> = dets
        .iter()
        .enumerate()
        .filter_map(|(i, det)| {
            if det["category_id"] != 3 || det["original_label"] == "seal" {
                return None;
            }
            let r = regions(std::slice::from_ref(det)).first()?.0;
            (r[2] - r[0] < 0.9 * width || r[3] - r[1] < 0.9 * height).then_some((i, r))
        })
        .collect();
    let area = |r: Bounds| (r[2] - r[0]) * (r[3] - r[1]);
    figures.sort_by(|a, b| area(a.1).total_cmp(&area(b.1)));
    figures
}

fn has_table_columns(html: &str) -> bool {
    let rows = crate::cached_regex!(r"(?is)<tr\b[^>]*>(.*?)</tr\s*>");
    let cells = crate::cached_regex!(r"(?is)<t[dh]\b[^>]*>(.*?)</t[dh]\s*>");
    let tags = crate::cached_regex!(r"(?s)<[^>]*>");
    let (mut balanced_rows, mut populated_rows) = (0, 0);
    for row in rows.captures_iter(html) {
        let mut lengths: Vec<_> = cells
            .captures_iter(&row[1])
            .map(|cell| {
                let text = crate::processing::inline_output::unescape_html(
                    &tags.replace_all(&cell[1], ""),
                );
                text.chars().filter(|c| !c.is_whitespace()).count()
            })
            .collect();
        lengths.sort_unstable_by(|a, b| b.cmp(a));
        balanced_rows +=
            usize::from(matches!(lengths.as_slice(), [a, b, ..] if *b > 0 && 4 * b >= *a));
        // A wide description column can dominate a genuine multi-column table.
        populated_rows += usize::from(matches!(lengths.as_slice(), [_, _, c, ..] if *c >= 8));
        if balanced_rows >= 2 || populated_rows >= 3 {
            return true;
        }
    }
    false
}

fn prose_media(dets: &[Value], lines: &[Bounds], width: f64, height: f64) -> Vec<usize> {
    let body: Vec<_> = regions(dets)
        .into_iter()
        .filter_map(|(bounds, category, _, _, _)| matches!(category, 0 | 1).then_some(bounds))
        .collect();
    dets.iter()
        .enumerate()
        .filter_map(|(index, det)| {
            let (region, category, _, _, label) = region(det)?;
            if !matches!(category, 3 | 5)
                || det["score"].as_f64().unwrap_or(1.) >= 0.6
                || !matches!(label, Some("image" | "table"))
            {
                return None;
            }
            let (rw, rh) = (region[2] - region[0], region[3] - region[1]);
            if rw * rh < 0.25 * width * height || rh < 0.5 * height {
                return None;
            }
            let long_lines: Vec<_> = lines
                .iter()
                .copied()
                .filter(|&line| {
                    let h = line[3] - line[1];
                    h > 0.
                        && line[2] - line[0] >= (0.45 * rw).max(5. * h)
                        && covered(line, region)
                        && !body.iter().any(|&b| covered(line, b))
                })
                .collect();
            if long_lines.len() < 12 {
                return None;
            }
            let aligned_prose = long_lines.iter().any(|anchor| {
                let (mut count, mut top, mut bottom) = (0, f64::INFINITY, f64::NEG_INFINITY);
                for line in &long_lines {
                    if (line[0] - anchor[0]).abs() <= 2. * (anchor[3] - anchor[1]) {
                        count += 1;
                        top = top.min(line[1]);
                        bottom = bottom.max(line[3]);
                    }
                }
                count >= 12 && bottom - top >= 0.3 * rh
            });
            let protected_table = category == 5
                && aligned_prose
                && (det["latex"].as_str().is_some_and(|s| !s.is_empty())
                    || det["html"].as_str().is_some_and(has_table_columns));
            (aligned_prose && !protected_table).then_some(index)
        })
        .collect()
}

fn format_figure_text(mut fragments: Vec<(Bounds, String)>) -> String {
    fragments.sort_by(|a, b| a.0[1].total_cmp(&b.0[1]).then(a.0[0].total_cmp(&b.0[0])));
    let mut rows: Vec<Vec<(Bounds, String)>> = Vec::new();
    for (b, text) in fragments {
        if let Some(row) = rows.last_mut() {
            let a = row[0].0;
            let overlap = b[3].min(a[3]) - b[1].max(a[1]);
            if overlap > 0.5 * (b[3] - b[1]).max(a[3] - a[1]) {
                row.push((b, text));
                continue;
            }
        }
        rows.push(vec![(b, text)]);
    }
    rows.iter_mut()
        .map(|row| {
            row.sort_by(|a, b| a.0[0].total_cmp(&b.0[0]));
            row.iter()
                .map(|(_, text)| text.trim())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub(super) fn native_text(model: &mut Value, page: &Value, scale: f64, width: f64, height: f64) {
    let (Some(dets), Some(blocks)) = (
        model["layout_dets"].as_array_mut(),
        page["blocks"].as_array(),
    ) else {
        return;
    };
    let regions = regions(dets);
    let mut table_cache = std::collections::HashMap::new();
    let mut missing = Vec::new();
    for line in blocks
        .iter()
        .filter_map(|b| b["lines"].as_array())
        .flatten()
    {
        let Some((b, text)) = native_line(line, scale) else {
            continue;
        };
        let mut boundary = false;
        let owned = regions.iter().any(|&(r, cat, _, html, label)| {
            if !covered(b, r) {
                return false;
            }
            if cat == 3 {
                return label == Some("seal")
                    || ((r[2] - r[0] < 0.9 * width || r[3] - r[1] < 0.9 * height)
                        && (short_figure_label(&text) || !between_text_blocks(b, &regions)));
            }
            if cat == 5 && ((b[1] < r[1] && r[1] < b[3]) || (b[1] < r[3] && r[3] < b[3])) {
                if let Some(html) = html {
                    let rows = table_cache.entry(html).or_insert_with(|| table_rows(html));
                    if !rows.is_empty() && !rows.iter().any(|row| row.contains(&key(&text))) {
                        boundary = true;
                        return false;
                    }
                }
            }
            true
        });
        if !owned {
            missing.push((b, text, boundary));
        }
    }
    let additions = text_detections(missing, &regions, true);
    dets.extend(additions);
}

fn text_detections(
    mut missing: Vec<(Bounds, String, bool)>,
    regions: &[Region<'_>],
    native: bool,
) -> Vec<Value> {
    missing.sort_by(|a, b| a.0[1].total_cmp(&b.0[1]).then(a.0[0].total_cmp(&b.0[0])));
    let mut groups: Vec<Vec<(Bounds, String, bool)>> = Vec::new();
    for line in missing {
        let [left, top, right, bottom] = line.0;
        let neighbor = groups
            .iter()
            .enumerate()
            .filter_map(|(i, g)| {
                let [l, t, r, b] = g.last()?.0;
                let h = (bottom - top).max(b - t);
                let gap = top - b;
                (gap >= -0.25 * h
                    && gap <= 1.5 * h
                    && (left - l).abs() <= 2. * h
                    && right.min(r) > left.max(l))
                .then_some((i, gap.abs(), (left - l).abs()))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.2.total_cmp(&b.2)));
        if let Some((i, _, _)) = neighbor {
            groups[i].push(line);
        } else {
            groups.push(vec![line]);
        }
    }
    let mut additions = Vec::new();
    for group in groups {
        let b = group
            .iter()
            .fold(group[0].0, |[l, t, r, b], ([x, y, w, h], _, _)| {
                [l.min(*x), t.min(*y), r.max(*w), b.max(*h)]
            });
        if group.len() == 1 && !group[0].2 {
            let h = b[3] - b[1];
            let (mut above, mut below, mut text_neighbor) = (false, false, false);
            for &(r, cat, _, _, _) in regions {
                if matches!(cat, 0 | 1 | 3 | 5) && b[2].min(r[2]) - b[0].max(r[0]) > (b[2] - b[0]) * 0.5 {
                    let a = (-h / 2. ..=h).contains(&(b[1] - r[3]));
                    let z = (-h / 2. ..=h).contains(&(r[1] - b[3]));
                    above |= a;
                    below |= z;
                    text_neighbor |= matches!(cat, 0 | 1) && (a || z);
                }
            }
            if !(above && below && text_neighbor) {
                let (_, text, _) = &group[0];
                additions.push(json!({"category_id":15,"poly":poly(b),"score":1.,
                    "text":text,"unassigned_text":true,"original_label":"text"}));
                continue;
            }
        }
        let (x, y) = ((b[0] + b[2]) / 2., (b[1] + b[3]) / 2.);
        let local = local_column_order(b, regions);
        let order = local.or_else(|| {
            regions
                .iter()
                .filter_map(|&(r, cat, order, _, _)| {
                    let order = order.filter(|o| *o >= 0.)?;
                    if matches!(cat, 2 | 15) {
                        return None;
                    }
                    Some((
                        (r[0] - x).max(x - r[2]).max(0.),
                        y - (r[1] + r[3]) / 2.,
                        order,
                        r[3] - r[1],
                    ))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.abs().total_cmp(&b.1.abs())))
                .map(|(_, dy, order, h)| (order + dy / (2. * (dy.abs() + h.max(1.)))).max(0.))
        });
        additions.push(json!({"category_id":1,"poly":poly(b),"score":1.,"original_label":"text","original_order":order}));
        additions.extend(group.into_iter().map(|(b,text,_)| json!({
            "category_id":15,"poly":poly(b),"score":1.,"original_label":"text",
            "original_order":order,"text":text,"docvortex_native_text":native,"layout_recovered_text":true
        })));
    }
    additions
}

// The standalone Emscripten layout module has no native XY-cut engine.
// Use the common nearest-anchor order for that target.
#[cfg(target_os = "emscripten")]
fn local_column_order(_: Bounds, _: &[Region<'_>]) -> Option<f64> {
    None
}

#[cfg(not(target_os = "emscripten"))]
fn local_column_order(b: Bounds, regions: &[Region<'_>]) -> Option<f64> {
    let neighbors: Vec<_> = regions
        .iter()
        .filter_map(|&(r, cat, order, _, _)| {
            (cat == 1 && b[3].min(r[3]) > b[1].max(r[1]))
                .then_some((r, order.filter(|v| *v >= 0.)?))
        })
        .collect();
    if neighbors.is_empty() || neighbors.iter().any(|(r, _)| r[2] >= b[0] && r[0] <= b[2]) {
        return None;
    }
    let mut boxes: Vec<_> = neighbors.iter().map(|&(r, _)| r).collect();
    let slot = boxes.len();
    boxes.push(b);
    let indices = crate::processing::native_visual_annotations::recovery_order(&boxes)?;
    if indices.first() == Some(&slot) {
        let order = neighbors.iter().map(|&(_, o)| o).reduce(f64::min)?;
        (order > 0.).then_some((order - 0.5).max(0.))
    } else if indices.last() == Some(&slot) {
        neighbors
            .iter()
            .map(|&(_, o)| o)
            .reduce(f64::max)
            .map(|o| o + 0.5)
    } else {
        None
    }
}

fn attach_recovered_row_fragments(dets: &mut [Value], reliable: &[Bounds]) {
    let bodies: Vec<_> = dets.iter().filter_map(region)
        .filter_map(|(b, cat, order, _, _)| (cat == 1).then_some((b, order))).collect();
    let anchors: Vec<_> = dets.iter().filter(|d| d["layout_recovered_text"] == true)
        .filter_map(region).map(|(b, _, order, _, _)| (b, order)).collect();
    let contains = |[l, t, r, b]: Bounds, [x0, y0, x1, y1]: Bounds| {
        l <= x0 && x0 < x1 && x1 <= r && t <= y0 && y0 < y1 && y1 <= b
    };
    for det in dets.iter_mut().filter(|d| d["unassigned_text"] == true) {
        let Some((b @ [x0, y0, x1, y1], _, _, _, _)) = region(det) else {
            continue;
        };
        if !reliable.contains(&b) {
            continue;
        }
        let mut owners = bodies.iter().filter(|&&(body, order)| {
            contains(body, b) && anchors.iter().any(|&(a @ [l, t, r, bot], anchor_order)| {
                let height = (y1 - y0).max(bot - t);
                order == anchor_order && contains(body, a)
                    && (0. ..=1.5 * height).contains(&(x0 - r).max(l - x1))
                    && y1.min(bot) - y0.max(t) >= 0.7 * height
            })
        });
        if let (Some(&(_, order)), None) = (owners.next(), owners.next()) {
            det.as_object_mut().unwrap().remove("unassigned_text");
            det["original_order"] = json!(order);
            det["layout_recovered_text"] = json!(true);
        }
    }
}

fn recovery_target(
    b: Bounds,
    regions: &[Region<'_>],
    pending_targets: &[(usize, Bounds)],
    width: f64,
    height: f64,
    body_ocr: bool,
    table_enabled: bool,
) -> Option<(bool, Option<usize>, bool)> {
    let owned = regions.iter().any(|&(r, cat, _, html, label)| {
        covered(b, r)
            && match cat {
                1 => !(r[0] <= b[0] && r[1] <= b[1] && b[2] <= r[2] && b[3] <= r[3]),
                16 => false,
                3 => label == Some("seal"),
                5 => !table_enabled || html.is_some_and(|s| !s.is_empty()),
                _ => true,
            }
    });
    if b[0] < b[2]
        && b[1] < b[3]
        && !owned
        && !regions.iter().any(|&r| conflicts_with_recognized(b, r))
    {
        let inside_text = regions
            .iter()
            .any(|&(r, cat, _, _, _)| matches!(cat, 0 | 1) && covered(b, r));
        let figure = pending_targets
            .iter()
            .find(|(_, r)| covered(b, *r))
            .map(|(i, _)| *i);
        let in_picture = regions.iter().any(|&(r, cat, _, _, _)| {
            cat == 3
                && (r[2] - r[0] < 0.9 * width || r[3] - r[1] < 0.9 * height)
                && covered(b, r)
        });
        let picture_gap = in_picture && !inside_text;
        if figure.is_some()
            || body_ocr && (!picture_gap || between_text_blocks(b, regions))
        {
            return Some((inside_text, figure, picture_gap));
        }
    }
    None
}

#[derive(Default)]
struct RecoveredLines {
    missing: Vec<(Bounds, String, bool)>,
    reliable: Vec<Bounds>,
}

impl RecoveredLines {
    fn push(&mut self, b: Bounds, text: String, score: f64, inside: bool, gap: bool, regions: &[Region<'_>]) {
        if score < 0.5 || text.trim().is_empty() || (gap && short_figure_label(&text))
            || repeats_recognized_text(b, &text, regions)
        {
            return;
        }
        if score >= 0.9 {
            self.reliable.push(b);
        }
        self.missing.push((b, text, inside));
    }

    fn finish(self, dets: &mut Vec<Value>, replacements: Vec<usize>, before_remove: impl FnOnce(&mut [Value])) -> Vec<Bounds> {
        let regions = retained_regions(dets, &replacements);
        let (confirmed, additions) = recover_paragraphs(
            dets, replacements, self.missing, &regions, &self.reliable,
        );
        before_remove(dets);
        for &(index, _) in confirmed.iter().rev() {
            dets.remove(index);
        }
        dets.extend(additions);
        confirmed.into_iter().map(|(_, b)| b).collect()
    }
}

fn retained_regions<'a>(dets: &'a [Value], replacements: &[usize]) -> Vec<Region<'a>> {
    dets.iter().enumerate()
        .filter(|(i, _)| !replacements.contains(i))
        .filter_map(|(_, d)| region(d)).collect()
}

fn recover_paragraphs(
    dets: &[Value],
    replacements: Vec<usize>,
    mut missing: Vec<(Bounds, String, bool)>,
    regions: &[Region<'_>],
    reliable: &[Bounds],
) -> (Vec<(usize, Bounds)>, Vec<Value>) {
    let (confirmed, rejected): (Vec<_>, Vec<_>) = replacements
        .into_iter()
        .filter_map(|index| region(&dets[index]).map(|r| (index, r.0)))
        .partition(|&(_, bounds)| {
            missing
                .iter()
                .filter(|(b, _, _)| covered(*b, bounds))
                .take(6)
                .count()
                == 6
        });
    missing.retain(|(b, _, _)| !rejected.iter().any(|&(_, bounds)| covered(*b, bounds)));
    let mut additions = text_detections(missing, regions, false);
    if !confirmed.is_empty() {
        attach_recovered_row_fragments(&mut additions, reliable);
    }
    (confirmed, additions)
}

/// Full-page OCR hosts supply recognized lines instead of detector crops.
/// Keep assigned lines in place and recover missing paragraphs and weak media.
#[cfg(any(test, target_os = "emscripten"))]
pub(crate) fn recover_full_page(
    scanned: bool,
    dets: &mut Vec<Value>,
    lines: &mut Vec<Value>,
    width: f64,
    height: f64,
) {
    let replacements = if scanned {
        let boxes: Vec<_> = lines.iter().filter_map(|d| region(d).map(|r| r.0)).collect();
        prose_media(dets, &boxes, width, height)
    } else {
        Vec::new()
    };
    let kept = retained_regions(dets, &replacements);
    let candidates: Vec<_> = replacements.iter().filter_map(|&i| region(&dets[i]).map(|r| r.0)).collect();
    let mut recovered = RecoveredLines::default();
    let mut consumed = Vec::with_capacity(lines.len());
    for line in lines.iter() {
        let target = region(line).and_then(|(b, _, _, content, _)| {
            let text = content?;
            let released = candidates.iter().any(|&r| covered(b, r));
            if !released && kept.iter().any(|&(r, cat, _, _, _)| {
                matches!(cat, 0 | 1 | 2 | 5 | 9) && covered(b, r)
            }) {
                return None;
            }
            let (inside, _, gap) = recovery_target(b, &kept, &[], width, height, true, true)?;
            let score = line["score"].as_f64().unwrap_or_default();
            let before = recovered.missing.len();
            recovered.push(b, text.to_owned(), score, inside, gap, &kept);
            (before < recovered.missing.len()).then_some((b, released))
        });
        consumed.push(target);
    }
    let confirmed = recovered.finish(dets, replacements, |_| {});
    let mut consumed = consumed.into_iter();
    lines.retain(|_| !consumed.next().flatten().is_some_and(|(b, released)| {
        !released || confirmed.iter().any(|&r| covered(b, r))
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scanned_prose_only_releases_weak_unstructured_media() {
        let media = json!({"category_id":3,"original_label":"image","score":0.4,
                           "poly":poly([0.,0.,440.,900.])});
        let lines: Vec<_> = (50..650)
            .step_by(30)
            .map(|y| [30., y as f64, 330., y as f64 + 10.])
            .collect();
        assert_eq!(
            prose_media(std::slice::from_ref(&media), &lines, 1000., 1000.),
            vec![0]
        );
        assert!(prose_media(std::slice::from_ref(&media), &lines[..5], 1000., 1000.).is_empty());
        let mut strong = media.clone();
        strong["score"] = json!(0.8);
        assert!(prose_media(&[strong], &lines, 1000., 1000.).is_empty());
        let mut body = media.clone();
        body["category_id"] = json!(1);
        assert!(prose_media(&[media.clone(), body], &lines, 1000., 1000.).is_empty());
        let mut table = media;
        table["category_id"] = json!(5);
        table["original_label"] = json!("table");
        table["html"] = json!(
            "<table><tr><td>A</td><td>Value</td></tr><tr><td>B</td><td>Value</td></tr></table>"
        );
        assert_eq!(
            prose_media(std::slice::from_ref(&table), &lines, 1000., 1000.),
            vec![0]
        );
        table["html"] = json!("<table><tr><td>Item</td><td>Value</td></tr><tr><td>Item</td><td>Value</td></tr></table>");
        assert!(prose_media(std::slice::from_ref(&table), &lines, 1000., 1000.).is_empty());
        let long_text = "Detailed description ".repeat(10);
        let row = format!(
            "<tr><td>{long_text}</td><td>Reference</td><td>Test result</td><td> </td></tr>"
        );
        table["html"] = json!(format!("<table>{}</table>", row.repeat(3)));
        assert!(prose_media(std::slice::from_ref(&table), &lines, 1000., 1000.).is_empty());
        let row = format!("<tr><td>{long_text}</td><td>A</td><td>B</td><td> </td></tr>");
        table["html"] = json!(format!("<table>{}</table>", row.repeat(3)));
        assert_eq!(prose_media(&[table], &lines, 1000., 1000.), vec![0]);
    }

    #[test]
    fn full_page_ocr_recovers_both_columns_without_duplicate_spans() {
        let mut dets = vec![
            json!({"category_id":5,"original_label":"table","score":0.36,
                   "html":"<table><tr><td>prose</td></tr></table>","poly":poly([0.,0.,440.,900.])}),
            json!({"category_id":3,"original_label":"image","score":0.38,
                   "poly":poly([500.,0.,940.,900.])}),
        ];
        let mut lines = Vec::new();
        for x in [30., 530.] {
            for y in (50..650).step_by(30) {
                lines.push(json!({"category_id":15,"score":0.99,"text":"body",
                    "poly":poly([x,y as f64,x+300.,y as f64+20.])}));
            }
        }
        lines.push(json!({"category_id":15,"score":0.99,"text":"caption",
            "poly":poly([0.,950.,100.,980.])}));
        recover_full_page(true, &mut dets, &mut lines, 1000., 1000.);
        assert!(lines.is_empty());
        assert_eq!(dets.iter().filter(|d| d["text"] == "caption").count(), 1);
        assert_eq!(dets.iter().filter(|d| d["category_id"] == 1).count(), 2);
        assert_eq!(dets.iter().filter(|d| d["category_id"] == 15).count(), 41);
        assert_eq!(dets.len(), 43);
    }

    #[test]
    fn native_recovery_geometry_ignores_trailing_line_breaks() {
        let line = json!({
            "bbox": [10, 5, 120, 15],
            "spans": [{"chars": [
                {"char": "A", "bbox": [10, 5, 18, 15]},
                {"char": "\r", "bbox": [120, 10, 120, 10]},
                {"char": "\n", "bbox": [120, 10, 120, 10]}
            ]}]
        });
        assert_eq!(
            native_line(&line, 2.),
            Some(([20., 10., 36., 30.], "A\r\n".into()))
        );
    }

    #[test]
    fn single_caption_between_title_and_picture_is_recovered() {
        let regions = vec![([0., 5., 100., 18.], 0, Some(1.), None, None),
                           ([0., 32., 100., 100.], 3, Some(2.), None, None)];
        let output = text_detections(vec![([0., 20., 100., 30.], "caption".into(), false)], &regions, false);
        assert!(output.iter().any(|d| d["category_id"] == 1));
        assert!(!output.iter().any(|d| d["unassigned_text"] == true));
    }

    #[test]
    fn recovery_preserves_recognized_formulas_and_lines() {
        let ocr = [0., 0., 100., 10.];
        let formula = ([50., 0., 90., 10.], 14, None, Some("w^2"), None);
        assert!(!covered(ocr, formula.0));
        assert!(conflicts_with_recognized(ocr, formula));
        let recognized = ([20., 0., 60., 10.], 15, None, Some("existing text"), None);
        assert!(conflicts_with_recognized(ocr, recognized));
        assert!(!conflicts_with_recognized([0., 11., 100., 21.], recognized));
    }

    #[test]
    fn recovery_preserves_headings_between_text_and_drops_local_repeats() {
        let above = ([0., 0., 100., 20.], 1, None, None, None);
        let below = ([0., 50., 100., 70.], 1, None, None, None);
        let heading = [20., 24., 80., 44.];
        assert!(between_text_blocks(heading, &[above, below]));
        assert!(!between_text_blocks(heading, &[above]));

        let recognized = ([20., 25., 90., 38.], 15, None, Some("Label and value"), None);
        assert!(repeats_recognized_text(heading, "Label", &[recognized]));
        assert!(!repeats_recognized_text(heading, "New label", &[recognized]));
        assert!(!repeats_recognized_text([120., 24., 180., 44.], "Label", &[recognized]));
        assert!(short_figure_label(" CD "));
        assert!(!short_figure_label("课前预习"));
    }

    #[test]
    fn native_table_edge_only_recovers_unrepresented_text() {
        let page = json!({"blocks":[{"lines":[
            {"bbox":[5,94,45,104],"spans":[{"chars":[{"char":"𝑧 Axial"}]}]},
            {"bbox":[5,75,45,85],"spans":[{"chars":[{"char":"internal"}]}]}
        ]}]});
        for (cell, expected) in [("Mean", 1), ("z</td><td>Axial", 0)] {
            let mut model = json!({"layout_dets":[
                {"category_id":5,"poly":poly([0.,0.,100.,100.]),"original_order":0,
                    "html":format!("<table><tr><td>{cell}</td></tr></table>")}
            ]});
            native_text(&mut model, &page, 1., 200., 200.);
            let dets = model["layout_dets"].as_array().unwrap();
            assert_eq!(
                dets.iter().filter(|d| d["text"] == "𝑧 Axial").count(),
                expected
            );
            assert!(!dets.iter().any(|d| d["text"] == "internal"));
        }
    }

    #[test]
    fn italic_shear_is_not_vertical_writing() {
        let line = |last: Bounds| {
            json!({"bbox":[0,0,20,20],"rotation":0.24,"spans":[{"chars":[
                {"char":"A","bbox":[0,0,5,5]},{"char":"B","bbox":last}
            ]}]})
        };
        assert_eq!(native_line(&line([7., 0., 12., 5.]), 1.).unwrap().1, "AB");
        assert!(native_line(&line([0., 7., 5., 12.]), 1.).is_none());
    }
}

#[test]
fn disabled_regions_crop_only_when_requested_or_empty() {
    use crate::legacy_page::{assets, render};
    use super::{DisabledMode, Request};
    let mut png = std::io::Cursor::new(Vec::new());
    image::RgbImage::new(100, 100)
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
    for (mode, found, count) in [
        (DisabledMode::Text, true, 0),
        (DisabledMode::Text, false, 2),
        (DisabledMode::Both, true, 2),
        (DisabledMode::Image, false, 2),
    ] {
        let mut dets = [
            json!({"category_id":5,"score":0.99,"original_order":0,"poly":[2,2,98,2,98,40,2,40]}),
            json!({"category_id":14,"score":0.99,"original_order":1,"poly":[2,60,98,60,98,98,2,98]}),
        ];
        let request = Request {
            table_enabled: false,
            formula_enabled: false,
            table_disabled_mode: mode,
            formula_disabled_mode: mode,
            ..Default::default()
        };
        let targets = disabled_regions(&mut dets, &request);
        assert_eq!(
            targets.len(),
            if mode == DisabledMode::Image { 0 } else { 2 }
        );
        if found {
            for (i, bounds) in targets {
                store_region_text(&mut dets[i], vec![(bounds, "x < y".into())]);
            }
        }
        let request = json!({"model":{"layout_dets":dets},"page_width":100,"page_height":100,
            "page_index":0,"scale":1.0,"formula_enabled":false});
        let output = assets::assemble(&request, png.get_ref(), &[], false, 0.9).unwrap();
        assert_eq!(output.assets.len(), count);
        let mut page = output.page;
        page["para_blocks"] = page["preproc_blocks"].take();
        let mut export =
            json!({"pages":[page],"make_mode":"mm_markdown","image_path_prefix":"images"});
        let md = render(&export).unwrap();
        assert_eq!(md.as_str().unwrap().matches("![](").count(), count);
        export["make_mode"] = json!("content_list");
        let list = render(&export).unwrap();
        assert_eq!(list.as_array().unwrap().len(), 2);
        for (item, kind) in list.as_array().unwrap().iter().zip(["table", "equation"]) {
            assert_eq!(item.get("img_path").is_some(), count > 0);
            if found {
                assert_eq!(item["type"], "text");
                assert_eq!(item["original_type"], kind);
                assert_eq!(item["text"], "x < y");
            } else {
                assert_eq!(item["type"], kind);
            }
        }
    }
}

#[test]
fn disabled_region_fallback_preserves_order_and_escapes_text() {
    let request = super::Request {
        table_enabled: false,
        formula_enabled: false,
        ..Default::default()
    };
    let mut dets = [
        json!({"category_id":5,"html":"old","poly":[0,0,90,0,90,40,0,40]}),
        json!({"category_id":14,"poly":[0,50,90,50,90,90,0,90]}),
    ];
    assert_eq!(disabled_regions(&mut dets, &request).len(), 2);
    assert!(dets[0].get("html").is_none());
    store_region_text(
        &mut dets[0],
        vec![
            ([40., 0., 60., 10.], "42".into()),
            ([0., 0., 30., 10.], "A & B".into()),
        ],
    );
    assert_eq!(dets[0]["html"], "<p>A &amp; B  42</p>\n");
    assert_eq!(dets[0]["text_fallback"], true);
    store_region_text(&mut dets[1], vec![([0., 50., 80., 80.], "x < y".into())]);
    assert_eq!(dets[1]["fallback_text"], "x < y");
    let mut empty = "\u{12}\u{f8f1}\u{fffd}".to_owned();
    clean_region_text(&mut empty);
    assert!(empty.is_empty());
}

#[cfg(not(target_os = "emscripten"))]
fn disabled_regions(dets: &mut [Value], request: &super::Request) -> Vec<(usize, Bounds)> {
    let table_boxes: Vec<Bounds> = if request.formula_pdf_only && request.table_enabled {
        dets.iter()
            .filter(|d| d["category_id"].as_i64() == Some(5))
            .filter_map(|d| region(d).map(|(b, ..)| b))
            .collect()
    } else {
        Vec::new()
    };
    let inside_table = |det: &Value| {
        if table_boxes.is_empty() {
            return false;
        }
        let Some((b, ..)) = region(det) else {
            return false;
        };
        let (cx, cy) = ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5);
        table_boxes
            .iter()
            .any(|tb| tb[0] <= cx && cx <= tb[2] && tb[1] <= cy && cy <= tb[3])
    };

    let mut targets = Vec::new();
    for (i, det) in dets.iter_mut().enumerate() {
        let has_latex = det["latex"].as_str().is_some_and(|s| !s.trim().is_empty());
        let mode = match det["category_id"].as_i64() {
            Some(5) if !request.table_enabled => request.table_disabled_mode,
            Some(8 | 14)
                if !request.formula_enabled
                    || (request.formula_pdf_only && !has_latex && !inside_table(det)) =>
            {
                request.formula_disabled_mode
            }
            Some(13) if request.formula_pdf_only && !has_latex && !inside_table(det) => {
                request.formula_disabled_mode
            }
            _ => continue,
        };
        let fields = det.as_object_mut().unwrap();
        for key in ["latex", "html", "text_fallback", "fallback_text"] {
            fields.remove(key);
        }
        det["disabled_mode"] = json!(mode);
        if mode != super::DisabledMode::Image {
            if let Some((bounds, ..)) = region(det) {
                targets.push((i, bounds));
            }
        }
    }
    targets
}

#[cfg(not(target_os = "emscripten"))]
fn clean_region_text(text: &mut String) {
    text.retain(|c| {
        c.is_whitespace()
            || !(c.is_control()
                || matches!(c, '\u{fffd}' | '\u{e000}'..='\u{f8ff}' | '\u{f0000}'..='\u{10ffff}'))
    });
}

#[cfg(not(target_os = "emscripten"))]
fn store_region_text(det: &mut Value, lines: Vec<(Bounds, String)>) {
    match det["category_id"].as_i64() {
        Some(5) => {
            let (boxes, texts): (Vec<_>, Vec<_>) = lines
                .iter()
                .map(|([l, t, r, b], text)| {
                    (
                        [[l, t], [r, t], [r, b], [l, b]],
                        rapiddoc_render::escape_html(text.trim()),
                    )
                })
                .unzip();
            det["html"] = json!(super::table_fallback::plain_html(&json!([boxes, texts])));
            det["text_fallback"] = json!(true);
        }
        Some(8 | 14) => det["fallback_text"] = json!(format_figure_text(lines)),
        Some(13) => {
            det["category_id"] = json!(15);
            det["text"] = json!(format_figure_text(lines));
            if let Some(fields) = det.as_object_mut() {
                fields.remove("disabled_mode");
            }
        }
        _ => det["image_text"] = json!(format_figure_text(lines)),
    }
}

#[cfg(not(target_os = "emscripten"))]
impl super::Engine {
    pub(super) fn recover_ocr_text(
        &mut self,
        page: &mut super::Page,
        resolve: &mut super::Resolver<'_>,
        body_ocr: bool,
        request: &super::Request,
        native: bool,
    ) -> Result<(), rapiddoc_core::Error> {
        use rapiddoc_inference::{crop::PipelineImage, recognition_batch::Image};
        let dets = page.plan["model"]["layout_dets"].as_array_mut().unwrap();
        let mut targets = disabled_regions(dets, request);
        if !body_ocr && !request.image_ocr && targets.is_empty() {
            if request.formula_pdf_only {
                dets.retain(|d| !(d["category_id"] == 13 && d["disabled_mode"].is_string()));
            }
            return Ok(());
        }
        let width = page.image.width as f64;
        let height = page.image.height as f64;
        let detect = |model: &mut rapiddoc_inference::Model| {
            if let Some(rgb) = &page.rendered_pixels {
                model.detect_model_rgb_slice(&rgb.data, rgb.width, rgb.height)
            } else {
                model.detect_model_png(&page.image.png)
            }
        };
        let mut boxes = Vec::new();
        if body_ocr {
            boxes = self.models.with_lazy("detector", resolve, detect)?;
        }
        let with_bounds = |item: &rapiddoc_inference::detection::Detection| {
            let [x, y] = item.points[0];
            item.points
                .iter()
                .fold([x, y, x, y], |[l, t, r, b], &[x, y]| {
                    [l.min(x), t.min(y), r.max(x), b.max(y)]
                })
                .map(f64::from)
        };
        let replacements =
            if body_ocr && !page.native_text && super::array(&page.facts["blocks"])?.is_empty() {
                let lines: Vec<_> = boxes.iter().map(with_bounds).collect();
                prose_media(dets, &lines, width, height)
            } else {
                Vec::new()
            };
        let regions = retained_regions(dets, &replacements);
        targets.retain(|(i, _)| !replacements.contains(i));
        if request.image_ocr {
            targets.extend(
                figure_regions(dets, width, height)
                    .into_iter()
                    .filter(|(i, _)| !replacements.contains(i)),
            );
        }
        if !body_ocr && targets.is_empty() {
            return Ok(());
        }
        let mut region_text = std::collections::BTreeMap::<usize, Vec<(Bounds, String)>>::new();
        if native && !targets.is_empty() {
            for line in page.facts["blocks"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|block| block["lines"].as_array())
                .flatten()
            {
                if let Some((b, mut text)) = native_line(line, page.image.scale) {
                    if let Some(&(i, _)) = targets.iter().find(|(_, r)| covered(b, *r)) {
                        if dets[i]["disabled_mode"].is_string() {
                            clean_region_text(&mut text);
                            if !text.trim().is_empty() {
                                region_text.entry(i).or_default().push((b, text));
                            }
                        } else if !regions
                            .iter()
                            .any(|&(r, cat, _, _, _)| cat != 3 && covered(b, r))
                        {
                            region_text.entry(i).or_default().push((b, text));
                        }
                    }
                }
            }
        }
        let pending_targets: Vec<_> = targets
            .into_iter()
            .filter(|(i, _)| !region_text.contains_key(i))
            .collect();
        if !body_ocr && !pending_targets.is_empty() {
            boxes = self.models.with_lazy("detector", resolve, detect)?;
        }
        let mut pending = Vec::new();
        for item in boxes {
            let b = with_bounds(&item);
            // Route media text before body recovery, without emitting duplicate paragraphs.
            if let Some(&(i, _)) = pending_targets
                .iter()
                .find(|(i, r)| dets[*i]["disabled_mode"].is_string() && covered(b, *r))
            {
                pending.push((b, item.points, false, Some(i), false));
                continue;
            }
            if let Some((inside, figure, gap)) = recovery_target(
                b, &regions, &pending_targets, width, height, body_ocr, request.table_enabled,
            ) {
                pending.push((b, item.points, inside, figure, gap));
            }
        }
        let mut recovered = RecoveredLines::default();
        if !pending.is_empty() {
            let image = PipelineImage::decode(&page.image.png, 16_000_000)?;
            for batch in pending.chunks(6) {
                let crops = batch
                    .iter()
                    .map(|(_, points, _, _, _)| {
                        image.crop_pixels(*points, 4_000_000).map(|crop| Image {
                            bgr: crop.bgr,
                            width: crop.width,
                            height: crop.height,
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let (items, crops): (Vec<_>, Vec<_>) = batch
                    .iter()
                    .zip(crops)
                    .filter(|((_, _, inside, figure, _), crop)| {
                        *inside
                            || figure.is_some()
                            || rapiddoc_inference::detection::has_foreground_ink(&crop.bgr)
                    })
                    .unzip();
                if crops.is_empty() {
                    continue;
                }
                let recognized = self.models.with_lazy("recognizer", resolve, |model| {
                    model.recognize_images(&crops, 6)
                })?;
                for ((b, _, inside, figure, picture_gap), result) in
                    items.into_iter().zip(recognized)
                {
                    if let Some(i) = figure {
                        if result.confidence < 0.5 || result.text.trim().is_empty() {
                            continue;
                        }
                        let mut text = result.text;
                        if dets[i]["disabled_mode"].is_string() {
                            clean_region_text(&mut text);
                        }
                        if !text.trim().is_empty() {
                            region_text.entry(i).or_default().push((b, text));
                        }
                    } else {
                        recovered.push(b, result.text, result.confidence as f64, inside, picture_gap, &regions);
                    }
                }
            }
        }
        recovered.finish(dets, replacements, |dets| {
            for (i, lines) in region_text {
                store_region_text(&mut dets[i], lines);
            }
        });
        if request.formula_pdf_only {
            dets.retain(|d| !(d["category_id"] == 13 && d["disabled_mode"].is_string()));
        }
        Ok(())
    }
}

#[cfg(all(test, not(target_os = "emscripten")))]
#[test]
fn pdf_only_formula_disabled_mode_skips_recognized_and_table_formulas() {
    use super::{DisabledMode, Request};
    let rect = |x0: f64, y0: f64, x1: f64, y1: f64| json!([x0, y0, x1, y0, x1, y1, x0, y1]);
    let mut dets = vec![
        // 0: recognized display formula -> must NOT be touched
        json!({"category_id": 14, "poly": rect(0., 0., 100., 40.), "latex": "x^{2}"}),
        // 1: unresolved display formula -> must get disabled_mode and target
        json!({"category_id": 14, "poly": rect(0., 50., 100., 90.)}),
        // 2: table body containing formula 3
        json!({"category_id": 5, "poly": rect(0., 100., 200., 200.)}),
        // 3: unresolved display formula INSIDE enabled table -> must be skipped
        json!({"category_id": 14, "poly": rect(20., 120., 120., 150.)}),
        // 4: unresolved inline formula outside table -> recovered into text (cat 15)
        json!({"category_id": 13, "poly": rect(0., 210., 60., 230.)}),
    ];
    let request = Request {
        formula_enabled: true,
        formula_pdf_only: true,
        formula_disabled_mode: DisabledMode::Both,
        table_enabled: true,
        ..Request::default()
    };
    let targets = disabled_regions(&mut dets, &request);
    assert_eq!(targets.len(), 2);
    assert_eq!(targets[0].0, 1);
    assert_eq!(targets[1].0, 4);
    assert_eq!(dets[0]["latex"], "x^{2}");
    assert!(dets[0]["disabled_mode"].is_null());
    assert_eq!(dets[1]["disabled_mode"], "both");
    assert!(dets[3]["disabled_mode"].is_null());
    store_region_text(&mut dets[4], vec![([0., 210., 60., 230.], "E=mc2".into())]);
    assert_eq!(dets[4]["category_id"], 15);
    assert_eq!(dets[4]["text"], "E=mc2");
    assert!(dets[4]["disabled_mode"].is_null());
}
