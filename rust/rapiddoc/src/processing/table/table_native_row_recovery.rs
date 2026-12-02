//! Recover sparse PDF records using physical rules and the original visual baselines.
//! Adapted from DocVortex 3b85c8c and ab45839 (MIT).
use super::{table_native_candidate, table_native_sparse as sparse, table_native_text as text};
use crate::legacy_page::Work;
use rapiddoc_core::Error;
use rapiddoc_native::text_boundary::python_alpha;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

type ColumnValues = BTreeMap<i64, String>;

pub(super) fn collapsed(candidate: &Value, input: &Value, work: &mut Work) -> Result<bool, Error> {
    let rows = candidate["rows"].as_u64().unwrap_or(0) as usize;
    let cols = candidate["cols"].as_u64().unwrap_or(0) as usize;
    if !matches!(
        candidate["source"].as_str(),
        Some("vector_grid" | "sparse_multiline")
    ) || input["rows"]
        .as_array()
        .is_none_or(|items| items.len() <= rows)
    {
        return Ok(false);
    }
    let glyphs: text::Text =
        serde_json::from_value(input.clone()).map_err(|_| crate::legacy_page::invalid())?;
    let by_source: BTreeMap<_, _> = glyphs
        .glyphs
        .iter()
        .map(|glyph| (glyph.source_index, glyph))
        .collect();
    let mut body = BTreeMap::<u64, BTreeMap<usize, ColumnValues>>::new();
    for cell in candidate["cells"].as_array().into_iter().flatten() {
        let row = cell["row"].as_u64().unwrap_or(0);
        if row == 0 || cell["rowspan"] != 1 || cell["colspan"] != 1 {
            continue;
        }
        let mut lines = BTreeMap::<i64, Vec<&text::Glyph>>::new();
        for index in cell["source_char_indices"].as_array().into_iter().flatten() {
            work.charge(1)?;
            if let Some(glyph) = index.as_i64().and_then(|id| by_source.get(&id)) {
                lines.entry(glyph.visual_row).or_default().push(glyph);
            }
        }
        if lines.len() < 2 {
            continue;
        }
        let mut values = BTreeMap::new();
        for (baseline, glyphs_in_line) in lines {
            let parts = text::cell_parts_with_work(
                &json!({"glyphs":glyphs_in_line,"median_height":glyphs.median_glyph_height}),
                work,
            )?;
            values.insert(
                baseline,
                parts["text"].as_str().unwrap_or_default().trim().to_owned(),
            );
        }
        body.entry(row)
            .or_default()
            .insert(cell["col"].as_u64().unwrap_or(0) as usize, values);
    }
    static NUMBER: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"^[+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$").unwrap()
    });
    for columns in body.values() {
        if rows == 2 && cols >= 3 {
            if let (Some(keys), Some(terminal)) = (columns.get(&0), columns.get(&(cols - 1))) {
                if consecutive_ids(keys, terminal) {
                    return Ok(true);
                }
            }
        }
        for (&col, values) in columns {
            let labels: Vec<_> = values
                .iter()
                .filter(|(_, value)| value.chars().next().is_some_and(python_alpha))
                .collect();
            if labels.len() < 2 {
                continue;
            }
            let measures: Vec<_> = columns
                .range((col + 1)..)
                .filter_map(|(_, values)| {
                    let nums = values
                        .iter()
                        .filter(|(_, value)| NUMBER.is_match(value))
                        .collect::<BTreeMap<_, _>>();
                    if nums.len() == 2 {
                        let mut nums = nums.values();
                        if NUMBER.is_match(&format!(
                            "{}{}",
                            nums.next().unwrap(),
                            nums.next().unwrap()
                        )) {
                            return None;
                        }
                    }
                    (nums.len() >= 2).then_some(nums)
                })
                .collect();
            if measures.len() < 2 {
                continue;
            }
            for (index, &(row, label)) in labels.iter().enumerate() {
                for &(peer, peer_label) in &labels[index + 1..] {
                    work.charge(measures.len())?;
                    if label != peer_label && measures.iter().filter(|m| {
                        matches!((m.get(row), m.get(peer)), (Some(a), Some(b)) if a != b)
                    }).take(2).count() >= 2 {
                        return Ok(true);
                    }
                }
            }
        }
    }
    Ok(false)
}

fn ascii_number(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

fn consecutive_ids(keys: &ColumnValues, terminal: &ColumnValues) -> bool {
    if keys.len() < 4 {
        return false;
    }
    let mut next: Option<Vec<u8>> = None;
    for (row, key) in keys {
        if !ascii_number(key) || !terminal.get(row).is_some_and(|s| ascii_number(s)) {
            return false;
        }
        let trimmed = key.trim_start_matches('0');
        let digits = if trimmed.is_empty() {
            b"0"
        } else {
            trimmed.as_bytes()
        };
        if next.as_deref().is_some_and(|n| n != digits) {
            return false;
        }
        let mut incremented = digits.to_vec();
        let mut carry = true;
        for digit in incremented.iter_mut().rev() {
            if *digit < b'9' {
                *digit += 1;
                carry = false;
                break;
            }
            *digit = b'0';
        }
        if carry {
            incremented.insert(0, b'1');
        }
        next = Some(incremented);
    }
    true
}

fn center(row: &text::Row) -> f64 {
    (row.bbox[1] + row.bbox[3]) / 2.
}

fn median(samples: &mut [f64], fallback: f64) -> f64 {
    if samples.is_empty() {
        return fallback;
    }
    samples.sort_by(f64::total_cmp);
    (samples[samples.len() / 2] + samples[(samples.len() - 1) / 2]) / 2.
}

fn support(count: usize) -> usize {
    3.max((0.60 * count as f64).ceil() as usize)
}

pub(super) fn corridors(
    text: &text::Text,
    width: f64,
    body: &[Vec<usize>],
    work: &mut Work,
) -> Result<Vec<[f64; 2]>, Error> {
    let needed = support(body.len());
    if body.len() < needed || text.glyphs.is_empty() {
        return Ok(Vec::new());
    }
    let em = text.median_glyph_height;
    let glyphs: BTreeMap<_, _> = text.glyphs.iter().map(|g| (g.glyph_id, g)).collect();
    let mut spaces = Vec::new();
    let mut edges = Vec::new();
    for row in &text.rows {
        let mut boxes: Vec<_> = row
            .glyph_ids
            .iter()
            .filter_map(|id| glyphs.get(id))
            .map(|g| [g.bbox[0], g.bbox[2]])
            .collect();
        work.charge(boxes.len())?;
        boxes.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
        spaces.extend(
            boxes
                .windows(2)
                .map(|p| p[1][0] - p[0][1])
                .filter(|gap| 0.6f64.max(0.20 * em) < *gap && *gap <= 0.50 * em),
        );
        let starts: Vec<_> = boxes.iter().map(|b| b[0]).collect();
        let mut ends: Vec<_> = boxes.into_iter().map(|b| b[1]).collect();
        ends.sort_by(f64::total_cmp);
        edges.push((starts, ends));
    }
    let space = median(&mut spaces, 0.28 * em);
    let min_width = (0.55 * em).max(text.median_glyph_width).max(2. * space);
    let min_row_gap = (0.65 * em)
        .max(1.2 * text.median_glyph_width)
        .max(2.3 * space);
    let extents: Vec<_> = body
        .iter()
        .map(|band| {
            band.iter()
                .fold([f64::INFINITY, f64::NEG_INFINITY], |[left, right], &i| {
                    [
                        left.min(text.rows[i].bbox[0]),
                        right.max(text.rows[i].bbox[2]),
                    ]
                })
        })
        .collect();
    let mut intervals: Vec<_> = text.glyphs.iter().map(|g| [g.bbox[0], g.bbox[2]]).collect();
    intervals.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let mut left = intervals[0][1];
    let mut cuts = Vec::new();
    for &[right, end] in &intervals[1..] {
        if 0. < left && left < right && right < width && right - left >= min_width {
            work.charge(extents.len() + edges.len())?;
            if extents
                .iter()
                .filter(|[lo, hi]| *lo < left && *hi > right)
                .count()
                >= needed
                && edges.iter().all(|(starts, ends)| {
                    let i = starts.partition_point(|x| *x < right);
                    let j = ends.partition_point(|x| *x <= left);
                    j == 0 || i == starts.len() || starts[i] - ends[j - 1] >= min_row_gap
                })
            {
                cuts.push([left, right]);
            }
        }
        left = left.max(end);
    }
    Ok(cuts)
}

fn interleaved_edges(
    text: &text::Text,
    rails: &[f64],
    height: f64,
) -> Option<(Vec<f64>, usize, bool)> {
    let em = text.median_glyph_height;
    let first = *rails.first()?;
    let last = *rails.last()?;
    let trailing: Vec<_> = text.rows.iter().filter(|row| center(row) > last).collect();
    let clipped = !trailing.is_empty();
    if clipped && trailing.iter().any(|row| row.bbox[1] < last - 0.5)
        || !clipped && (height - last).abs() > 3.0f64.max(em)
    {
        return None;
    }
    let header: Vec<_> = text.rows.iter().filter(|row| center(row) < first).collect();
    if header.len() > 2
        || header.iter().any(|row| row.bbox[3] > first + 0.5)
        || header.is_empty() && first.abs() > 3.0f64.max(em)
    {
        return None;
    }
    let first_body = usize::from(!header.is_empty());
    let mut edges = vec![0.];
    edges.extend_from_slice(&rails[1 - first_body..rails.len() - usize::from(!clipped)]);
    edges.push(height);
    (edges.len() >= first_body + 4).then_some((edges, first_body, clipped))
}

fn connected(
    text: &text::Text,
    band: &[usize],
    occupancy: &[BTreeSet<usize>],
    work: &mut Work,
) -> Result<bool, Error> {
    let mut pending = vec![band[0]];
    let mut remaining = band[1..].to_vec();
    while let Some(a) = pending.pop() {
        work.charge(remaining.len())?;
        let aa = text.rows[a].bbox;
        remaining.retain(|&b| {
            let bb = text.rows[b].bbox;
            let neighbors = aa[3].min(bb[3]) - aa[1].max(bb[1]) >= 0.20 * text.median_glyph_height
                && occupancy[a].is_disjoint(&occupancy[b]);
            if neighbors {
                pending.push(b);
            }
            !neighbors
        });
    }
    Ok(remaining.is_empty())
}

pub(super) fn ruled_candidate_misses_columns(
    input: &Value,
    source: &Value,
    candidate: &Value,
    work: &mut Work,
) -> Result<bool, Error> {
    if candidate["source"] != "sparse_hybrid"
        || !candidate["issues"]
            .as_array()
            .is_some_and(|issues| issues.iter().any(|issue| issue == "evidence=text_network"))
    {
        return Ok(false);
    }
    let cells = candidate["cells"]
        .as_array()
        .ok_or_else(crate::legacy_page::invalid)?;
    if cells
        .iter()
        .any(|cell| cell["colspan"] != 1 || cell["rowspan"] != 1)
    {
        return Ok(false);
    }
    let (width, height, _) = sparse::dimensions(input)?;
    let text: text::Text =
        serde_json::from_value(source.clone()).map_err(|_| crate::legacy_page::invalid())?;
    let tolerance = 0.6f64.max(0.12 * text.median_glyph_height);
    let rules = sparse::local_rules(input, width, height)?;
    let Some(rails) = horizontal_rails(&rules, width, tolerance, work)? else {
        return Ok(false);
    };
    if rules.iter().any(|r| {
        r.orientation == "vertical" && tolerance < r.coordinate && r.coordinate < width - tolerance
    }) {
        return Ok(false);
    }
    let Some((edges, first_body, _)) = interleaved_edges(&text, &rails, height) else {
        return Ok(false);
    };
    let mut units = vec![Vec::new(); edges.len() - 1];
    for (index, row) in text.rows.iter().enumerate() {
        let y = center(row);
        if y < 0. || y >= height {
            return Ok(false);
        }
        units[edges.partition_point(|edge| *edge <= y) - 1].push(index);
    }
    if units[first_body..].iter().any(|unit| unit.len() != 1) {
        return Ok(false);
    }
    let gaps = corridors(&text, width, &units[first_body..], work)?;
    let margin = 0.15f64.max(0.03 * text.median_glyph_width);
    for cell in cells.iter().filter(|cell| cell["row"] == 0) {
        let Some([left, _, right, _]) = text::normalize_bbox(&cell["bbox"])? else {
            continue;
        };
        if gaps
            .iter()
            .any(|[lo, hi]| left + margin < *lo && *hi < right - margin)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

fn horizontal_rails(
    rules: &[sparse::Rule],
    width: f64,
    tolerance: f64,
    work: &mut Work,
) -> Result<Option<Vec<f64>>, Error> {
    let rails: Vec<_> = sparse::clusters(
        rules
            .iter()
            .filter(|r| r.orientation == "horizontal" && r.end - r.start >= 0.90 * width)
            .map(|r| r.coordinate)
            .collect(),
        tolerance,
        work,
    )?
    .into_iter()
    .map(|(y, _)| y)
    .collect();
    if rails.len() < 3 {
        return Ok(None);
    }
    for rule in rules
        .iter()
        .filter(|r| r.orientation == "horizontal" && r.end - r.start < 0.90 * width)
    {
        work.charge(rails.len())?;
        if !rails
            .iter()
            .any(|y| (rule.coordinate - y).abs() <= tolerance)
        {
            return Ok(None);
        }
    }
    Ok(Some(rails))
}

pub(super) fn recover(
    request: &Value,
    allow_interleaved: bool,
    work: &mut Work,
) -> Result<Option<Value>, Error> {
    let input = &request["table_input"];
    let (width, height, _) = sparse::dimensions(input)?;
    let text: text::Text = serde_json::from_value(request["text"].clone())
        .map_err(|_| crate::legacy_page::invalid())?;
    let em = text.median_glyph_height;
    let tolerance = 0.6f64.max(0.12 * em);
    let rules = sparse::local_rules(input, width, height)?;
    let vertical: Vec<_> = rules
        .iter()
        .filter(|r| {
            r.orientation == "vertical"
                && tolerance < r.coordinate
                && r.coordinate < width - tolerance
        })
        .collect();
    let Some(rails) = horizontal_rails(&rules, width, tolerance, work)? else {
        return Ok(None);
    };
    if text.rows.len() >= 7
        && vertical
            .iter()
            .all(|r| r.start <= tolerance && r.end >= height - tolerance)
    {
        let physical = sparse::clusters(
            vertical.iter().map(|r| r.coordinate).collect(),
            tolerance,
            work,
        )?
        .into_iter()
        .map(|(x, _)| x)
        .collect::<Vec<_>>();
        if let Some(candidate) = paired(&text, &rails, &physical, request, width, height, work)? {
            return Ok(Some(candidate));
        }
    }
    if !allow_interleaved || !vertical.is_empty() {
        return Ok(None);
    }
    let Some((edges, first_body, clipped)) = interleaved_edges(&text, &rails, height) else {
        return Ok(None);
    };
    let mut bands = vec![Vec::new(); edges.len() - 1];
    for (index, row) in text.rows.iter().enumerate() {
        let center = center(row);
        if center < 0. || center >= height || row.bbox[3] - row.bbox[1] > 3. * em {
            return Ok(None);
        }
        bands[edges.partition_point(|y| *y <= center) - 1].push(index);
    }
    if bands.iter().any(Vec::is_empty)
        || text.glyphs.iter().any(|glyph| {
            let i = edges
                .partition_point(|y| *y <= glyph.bbox[1] + 0.15 * em)
                .max(1);
            i < edges.len() - 1 && edges[i] < glyph.bbox[3] - 0.15 * em
        })
    {
        return Ok(None);
    }
    let body = &bands[first_body..];
    let skip = first_body + usize::from(first_body == 0 && body[0].len() == 1);
    let mut heights: Vec<_> = edges[skip..]
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .collect();
    if heights.is_empty()
        || heights.iter().copied().fold(0., f64::max)
            > 3. * heights.iter().copied().fold(f64::INFINITY, f64::min)
    {
        return Ok(None);
    }
    if clipped {
        let last = heights.pop().unwrap();
        if heights.is_empty() {
            return Ok(None);
        }
        let typical = median(&mut heights, 0.);
        if last < 0.50 * typical || last > 1.60 * typical {
            return Ok(None);
        }
    }
    let cuts = corridors(&text, width, body, work)?
        .into_iter()
        .map(|[left, right]| (left + right) / 2.)
        .collect::<Vec<_>>();
    let cols = cuts.len() + 1;
    if !(3..=20).contains(&cols) {
        return Ok(None);
    }
    let row_indices: BTreeMap<_, _> = text
        .rows
        .iter()
        .enumerate()
        .map(|(i, r)| (r.row_index, i))
        .collect();
    let mut occupied = vec![BTreeSet::new(); text.rows.len()];
    for g in &text.glyphs {
        if let Some(&index) = row_indices.get(&g.visual_row) {
            occupied[index].insert(cuts.partition_point(|x| *x <= (g.bbox[0] + g.bbox[2]) / 2.));
        }
    }
    let band_columns: Vec<BTreeSet<_>> = bands
        .iter()
        .map(|band| {
            band.iter()
                .flat_map(|&index| occupied[index].iter().copied())
                .collect()
        })
        .collect();
    let needed = support(body.len());
    if (0..cols).any(|col| {
        band_columns[first_body..]
            .iter()
            .filter(|columns| columns.contains(&col))
            .count()
            < needed
    }) || first_body != 0 && band_columns[0].len() < 3.max((0.80 * cols as f64).ceil() as usize)
        || body.iter().filter(|band| band.len() >= 2).count() < needed
    {
        return Ok(None);
    }
    for band in body {
        if !connected(&text, band, &occupied, work)? {
            return Ok(None);
        }
    }
    build(
        request,
        &text,
        &edges,
        &cuts,
        width,
        "ruled_interleaved_bands",
        work,
    )
}

fn build(
    request: &Value,
    text: &text::Text,
    edges: &[f64],
    cuts: &[f64],
    width: f64,
    evidence: &str,
    work: &mut Work,
) -> Result<Option<Value>, Error> {
    let tracks: Vec<_> = std::iter::once(0.)
        .chain(cuts.iter().copied())
        .chain(std::iter::once(width))
        .collect();
    let cols = tracks.len() - 1;
    work.charge(text.glyphs.len() + (edges.len() - 1) * cols)?;
    let specs: Vec<_> = edges
        .windows(2)
        .enumerate()
        .flat_map(|(row, y)| {
            tracks.windows(2).enumerate().map(move |(col, x)| {
            json!({"row":row,"col":col,"rowspan":1,"colspan":1,"bbox":[x[0],y[0],x[1],y[1]]})
        })
        })
        .collect();
    let output = table_native_candidate::build_with_work(
        &json!({
            "source":"sparse_multiline","rows":edges.len()-1,"cols":cols,"specs":specs,
            "text":request["text"],"structure_support":1.,"row_stability":1.,"column_stability":1.,
            "issues":[format!("evidence={evidence}"),format!("corridors={}",cuts.len())],"use_grid_index":true
        }),
        work,
    )?;
    let candidate = &output["candidate"];
    if candidate["text_capture"].as_f64() != Some(1.)
        || candidate["order_consistency"].as_f64() != Some(1.)
        || candidate["score"].as_f64().is_none_or(|score| score < 0.98)
        || output["diagnostics"]["ambiguous_glyph_ratio"].as_f64() != Some(0.)
    {
        return Ok(None);
    }
    let sources: Vec<_> = candidate["cells"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|c| {
            c["source_char_indices"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_i64)
        })
        .collect();
    if sources.len() != text.glyphs.len()
        || sources.iter().collect::<BTreeSet<_>>().len() != sources.len()
    {
        return Ok(None);
    }
    Ok(Some(candidate.clone()))
}

fn paired(
    text: &text::Text,
    rails: &[f64],
    physical: &[f64],
    request: &Value,
    width: f64,
    height: f64,
    work: &mut Work,
) -> Result<Option<Value>, Error> {
    static KEY: LazyLock<regex::Regex> =
        LazyLock::new(|| regex::Regex::new(r"^[0-9]+(?:\.\d+)?$").unwrap());
    static ANNOTATION: LazyLock<regex::Regex> =
        LazyLock::new(|| regex::Regex::new(r"^\([\d\s.±+−–-]+\)$").unwrap());
    let tolerance = 1.0f64.max(0.15 * text.median_glyph_height);
    if rails.len() != 3 || rails[0] > tolerance || height - rails[2] > tolerance {
        return Ok(None);
    }
    let first_body = text.rows.partition_point(|row| center(row) < rails[1]);
    let body = &text.rows[first_body..];
    if first_body != 1
        || body.len() < 6
        || body.len() % 2 != 0
        || text.rows[0].bbox[3] > rails[1] + 0.25
        || body[0].bbox[1] < rails[1] - 0.25
        || body
            .windows(2)
            .any(|pair| pair[0].bbox[3] > pair[1].bbox[1])
    {
        return Ok(None);
    }
    let units: Vec<_> = (first_body..text.rows.len())
        .step_by(2)
        .map(|i| vec![i, i + 1])
        .collect();
    let corridors = corridors(text, width, &units, work)?;
    let cuts = if physical.is_empty() {
        corridors
            .iter()
            .map(|[left, right]| (left + right) / 2.)
            .collect::<Vec<_>>()
    } else if physical.len() == corridors.len()
        && physical
            .iter()
            .zip(&corridors)
            .all(|(x, [left, right])| *x >= left - 0.25 && *x <= right + 0.25)
    {
        physical.to_vec()
    } else {
        return Ok(None);
    };
    let cols = cuts.len() + 1;
    if !(4..=20).contains(&cols) {
        return Ok(None);
    }
    let tracks: Vec<_> = std::iter::once(0.)
        .chain(cuts.iter().copied())
        .chain(std::iter::once(width))
        .collect();
    let mut keys = BTreeSet::new();
    let mut inner = None;
    let mut edges = vec![0., rails[1]];
    for pair in body.chunks_exact(2) {
        let (Some(main), Some(extra)) = (
            slots(&pair[0], &cuts, &tracks),
            slots(&pair[1], &cuts, &tracks),
        ) else {
            return Ok(None);
        };
        let current: BTreeSet<_> = extra.keys().copied().collect();
        if main.len() != cols
            || current.len() < 2
            || current.contains(&0)
            || current.contains(&(cols - 1))
            || inner.as_ref().is_some_and(|old| old != &current)
            || !KEY.is_match(main[&0])
            || !keys.insert(main[&0])
            || !main[&(cols - 1)].chars().any(python_alpha)
            || !extra.values().all(|value| ANNOTATION.is_match(value))
        {
            return Ok(None);
        }
        inner = Some(current);
    }
    for pair in body[1..].windows(2).step_by(2) {
        edges.push((pair[0].bbox[3] + pair[1].bbox[1]) / 2.);
    }
    edges.push(height);
    build(
        request,
        text,
        &edges,
        &cuts,
        width,
        "paired_sparse_rows",
        work,
    )
}

fn slots<'a>(r: &'a text::Row, cuts: &[f64], tracks: &[f64]) -> Option<BTreeMap<usize, &'a str>> {
    let mut slots = BTreeMap::new();
    for token in &r.tokens {
        let [left, _, right, _] = token.bbox;
        let col = cuts.partition_point(|x| *x <= (left + right) / 2.);
        if left < tracks[col] - 0.25
            || right > tracks[col + 1] + 0.25
            || slots.insert(col, token.text.as_str()).is_some()
        {
            return None;
        }
    }
    Some(slots)
}
