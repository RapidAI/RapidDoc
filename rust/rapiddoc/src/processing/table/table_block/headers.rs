//! Recover a single detached header row. Adapted from DocVortex ab45839 (MIT).

use super::*;
use crate::legacy_model::{table_native_candidate, table_native_text as text};
use rapiddoc_native::{python_decimal, text_boundary::python_alpha};
use std::{collections::BTreeMap, sync::LazyLock};

pub(super) struct Header {
    pub bbox: Box4,
    pub lines: BTreeSet<i64>,
    pub html: String,
}

fn measure(value: &str) -> bool {
    static NUMERIC: LazyLock<regex::Regex> =
        LazyLock::new(|| regex::Regex::new(r"^[<>≤≥+-]?\d[\d.,\s–—/+-]*(?:%|[kKmMbB])?$").unwrap());
    static HEX: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"^0[xX][0-9a-fA-F]+(?:(?:\s*,\s*|\s+)0[xX][0-9a-fA-F]+)*$").unwrap()
    });
    let value = value.trim_matches(python_space);
    NUMERIC.is_match(value) || HEX.is_match(value)
}

fn caption(value: &str) -> bool {
    static CAPTION: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"(?i)^(?:(?:table|tab\.?)[\s:.–—-]*(?:\d+|[ivxlcdm]+)\b|表格?\s*[0-9０-９一二三四五六七八九十]+)").unwrap()
    });
    CAPTION.is_match(value.trim_matches(python_space))
}

fn intersection(a: Box4, b: Box4) -> bool {
    a[0].max(b[0]) < a[2].min(b[2]) && a[1].max(b[1]) < a[3].min(b[3])
}

fn column_tracks(cells: &[Value], cols: usize, em: f64) -> Option<Vec<f64>> {
    let mut edges: Vec<Option<f64>> = vec![None; cols + 1];
    for cell in cells {
        let b = rect(&cell["bbox"]).ok()?;
        let col = cell["col"].as_u64()? as usize;
        let end = col + cell["colspan"].as_u64()? as usize;
        for (index, x) in [(col, b[0]), (end, b[2])] {
            let expected = edges.get_mut(index)?.get_or_insert(x);
            if (*expected - x).abs() > 0.05 * em {
                return None;
            }
        }
    }
    let tracks: Vec<_> = edges.into_iter().collect::<Option<_>>()?;
    tracks
        .windows(2)
        .all(|pair| pair[1] > pair[0])
        .then_some(tracks)
}

fn align(
    group: &[&text::Glyph],
    bounds: &[f64],
    samples: &[&Value],
    body_glyphs: &BTreeMap<i64, &Value>,
    em: f64,
) -> Result<bool, Error> {
    let left = group
        .iter()
        .map(|g| g.bbox[0])
        .fold(f64::INFINITY, f64::min);
    let right = group
        .iter()
        .map(|g| g.bbox[2])
        .fold(f64::NEG_INFINITY, f64::max);
    if ((left + right - bounds[0] - bounds[1]) / 2.).abs() <= 0.7 * em {
        return Ok(true);
    }
    let label = [left, (left + right) / 2., right];
    let mut consistent = [true; 3];
    for sample in samples {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for id in array(&sample["source_char_indices"], 5000)? {
            if let Some(glyph) = body_glyphs.get(&integer(id)?) {
                let b = rect(&glyph["bbox"])?;
                lo = lo.min(b[0]);
                hi = hi.max(b[2]);
            }
        }
        if lo > hi {
            return Ok(false);
        }
        for (i, x) in [lo, (lo + hi) / 2., hi].into_iter().enumerate() {
            consistent[i] &= (label[i] - x).abs() <= 0.4 * em;
        }
    }
    Ok(consistent.into_iter().any(|same| same))
}

fn line_owners(
    lines: &[Line<'_>],
    search: Box4,
    angle: i64,
    members: &BTreeSet<i64>,
    protected: &BTreeSet<i64>,
    work: &mut Work,
) -> Result<Option<BTreeSet<i64>>, Error> {
    let mut owners = BTreeSet::new();
    let mut covered = BTreeSet::new();
    for line in lines
        .iter()
        .filter(|line| line.angle == angle && intersection(line.bbox, search))
    {
        let Some(line_chars) = line.value["chars"].as_array() else {
            continue;
        };
        work.charge(line_chars.len())?;
        let sources: BTreeSet<_> = line_chars
            .iter()
            .filter_map(|c| {
                let ch = c["char"].as_str()?;
                (!ch.trim_matches(python_space).is_empty())
                    .then(|| c["char_idx"].as_i64())
                    .flatten()
            })
            .collect();
        if sources.is_disjoint(members) {
            continue;
        }
        let value = line.value["text"].as_str().unwrap();
        if protected.contains(&line.source)
            || !sources.is_subset(members)
            || !sources.is_disjoint(&covered)
            || caption(value)
            || note(value)
        {
            return Ok(None);
        }
        covered.extend(sources);
        owners.insert(line.source);
    }
    Ok((&covered == members).then_some(owners))
}

pub(super) fn recover(
    source: &Value,
    input: &Value,
    body: &Value,
    content: &str,
    lines: &[Line<'_>],
    protected: &BTreeSet<i64>,
    accepted: &[Box4],
    work: &mut Work,
) -> Result<Option<Header>, Error> {
    let Some(body_markup) = content.strip_prefix("<table><tbody>") else {
        return Ok(None);
    };
    let rows = integer(&body["rows"])?;
    let cols = integer(&body["cols"])? as usize;
    if rows < 3 || cols < 3 {
        return Ok(None);
    }
    let cells = array(&body["cells"], 2000)?;
    let mut measures = BTreeMap::<usize, Vec<&Value>>::new();
    for cell in cells {
        work.charge(1)?;
        if cell["row"].as_u64().is_some_and(|r| r < 3)
            && cell["rowspan"] == 1
            && cell["colspan"] == 1
            && cell["content"].as_str().is_some_and(measure)
        {
            measures
                .entry(integer(&cell["col"])? as usize)
                .or_default()
                .push(cell);
        }
    }
    measures.retain(|_, group| group.len() >= 2 && group.iter().any(|cell| cell["row"] == 0));
    if measures.len() < 2 {
        return Ok(None);
    }
    let em = number(&body["text"]["median_glyph_height"])?;
    let angle = integer(&input["angle"])?;
    let sideways = matches!(angle, 90 | 270);
    let page = [
        number(&input["page_size"][0])?,
        number(&input["page_size"][1])?,
    ];
    let upright_size = if sideways { [page[1], page[0]] } else { page };
    let inverse = (360 - angle).rem_euclid(360);
    let [left, top, right, bottom] = rotate(rect(&input["table_bbox"])?, page, angle);
    let top_limit = (top - 3.2 * em).max(0.);
    if top_limit >= top {
        return Ok(None);
    }
    let orientation = if sideways { "vertical" } else { "horizontal" };
    let mut supported_rail = false;
    for rule in array(&source["drawing_lines"], 5000)? {
        work.charge(1)?;
        if rule["orientation"] != orientation {
            continue;
        }
        let b = rotate(candidate_rect(&rule["bbox"])?, page, angle);
        let y = (b[1] + b[3]) / 2.;
        let overlap = right.min(b[2]) - left.max(b[0]);
        if overlap <= 0. || y < top_limit || y > top + 0.2 * em {
            continue;
        }
        if y < top - 0.2 * em {
            // An upper partial rule may belong to a multi-level header.
            return Ok(None);
        }
        supported_rail |= overlap >= 0.95 * (right - left);
    }
    let Some(tracks) = supported_rail
        .then(|| column_tracks(cells, cols, em))
        .flatten()
    else {
        return Ok(None);
    };
    let search = rotate([left, top_limit, right, top], upright_size, inverse);
    if !lines
        .iter()
        .any(|line| line.angle == angle && intersection(search, line.bbox))
    {
        return Ok(None);
    }
    let native = text::prepare_with_work(
        &value_object!({
            "table_bbox":search,"page_size":page,"angle":angle,"chars":input["chars"]
        }),
        work,
    )?;
    let Some(native) = native else {
        return Ok(None);
    };
    let Some(row) = native.rows.last() else {
        return Ok(None);
    };
    let height = top - top_limit;
    if row.bbox[3] < height - 0.45 * em
        || !(0.65 * em..=1.35 * em).contains(&(row.bbox[3] - row.bbox[1]))
    {
        return Ok(None);
    }
    let glyphs: BTreeMap<_, _> = native.glyphs.iter().map(|g| (g.glyph_id, g)).collect();
    let mut selected: Vec<_> = row.glyph_ids.iter().map(|id| glyphs[id]).collect();
    selected.sort_by(|a, b| a.bbox[0].total_cmp(&b.bbox[0]));
    let mut groups = BTreeMap::<usize, Vec<&text::Glyph>>::new();
    let mut previous: Option<(usize, f64)> = None;
    for glyph in &selected {
        let [a, _, b, _] = glyph.bbox;
        let col = tracks
            .partition_point(|x| *x <= (a + b) / 2.)
            .saturating_sub(1);
        if glyph.writing_angle != Some(0)
            || col >= cols
            || a < tracks[col] - 0.16 * em
            || b > tracks[col + 1] + 0.16 * em
            || previous.is_some_and(|(old, end)| old != col && a - end < 0.30 * em)
        {
            return Ok(None);
        }
        groups.entry(col).or_default().push(glyph);
        previous = Some((col, b));
    }
    if (groups.len() as f64) < 3.0f64.max(0.65 * cols as f64)
        || measures.keys().any(|col| !groups.contains_key(col))
    {
        return Ok(None);
    }
    let body_glyphs: BTreeMap<_, _> = array(&body["text"]["glyphs"], 5000)?
        .iter()
        .filter_map(|g| g["source_index"].as_i64().map(|id| (id, g)))
        .collect();
    let mut labels = BTreeMap::new();
    for (col, glyphs) in &groups {
        let parts = text::cell_parts_with_work(
            &json!({"glyphs":glyphs,"median_height":native.median_glyph_height}),
            work,
        )?;
        labels.insert(*col, parts["text"].as_str().ok_or_else(invalid)?.to_owned());
    }
    if !labels.values().any(|value| value.chars().any(python_alpha)) {
        return Ok(None);
    }
    let mut changes = 0;
    for (&col, samples) in &measures {
        if !align(
            &groups[&col],
            &tracks[col..=col + 1],
            samples,
            &body_glyphs,
            em,
        )? {
            return Ok(None);
        }
        let label = &labels[&col];
        if !measure(label)
            || label.chars().all(|ch| python_decimal(ch).is_some())
                && samples.iter().all(|c| {
                    c["content"]
                        .as_str()
                        .is_some_and(|value| value.contains('.'))
                })
        {
            changes += 1;
        }
    }
    if 2 * changes <= measures.len() {
        return Ok(None);
    }
    let members: BTreeSet<_> = selected.iter().map(|g| g.source_index).collect();
    if members.len() != selected.len() || members.iter().any(|id| body_glyphs.contains_key(id)) {
        return Ok(None);
    }
    let Some(owners) = line_owners(lines, search, angle, &members, protected, work)? else {
        return Ok(None);
    };
    let header_top = top_limit + row.bbox[1];
    let header_bbox = rotate([left, header_top, right, top], upright_size, inverse);
    if accepted.iter().any(|&b| intersection(b, header_bbox)) {
        return Ok(None);
    }
    if let Some(images) = source["image_bboxes"].as_array() {
        for image in images {
            if intersection(rect(image)?, header_bbox) {
                return Ok(None);
            }
        }
    }
    let header_cells: Vec<_> = (0..cols).map(|col| {
        json!({"row":0,"col":col,"rowspan":1,"colspan":1,"content":labels.get(&col).map_or("",String::as_str)})
    }).collect();
    let mut html = table_native_candidate::render(&json!({"rows":1,"cells":header_cells}))?;
    html.truncate(html.len() - "</tbody></table>".len());
    html.push_str(body_markup);
    Ok(Some(Header {
        bbox: rotate([left, header_top, right, bottom], upright_size, inverse),
        lines: owners,
        html,
    }))
}

pub(super) fn without_header_caption_lines(
    candidate: &Value,
    lines: &[Line<'_>],
    header: &BTreeSet<i64>,
) -> Result<Option<Value>, Error> {
    let mut modified = false;
    let mut annotations = Vec::new();
    for annotation in array(&candidate["annotations"], 2000)? {
        let mut indices = ids(&annotation["line_indices"])?;
        if annotation["kind"] != "caption" || indices.is_disjoint(header) {
            annotations.push(annotation.clone());
            continue;
        }
        modified = true;
        indices.retain(|id| !header.contains(id));
        let mut geometry = Map::new();
        let mut bounds = None;
        for line in lines.iter().filter(|line| indices.contains(&line.source)) {
            let key = line.source.to_string();
            let bbox = annotation["line_bboxes"]
                .get(&key)
                .cloned()
                .unwrap_or_else(|| json!(line.bbox));
            bounds = Some(bounds.map_or_else(|| bbox.clone(), |a| union_value(&a, &bbox)));
            geometry.insert(key, bbox);
        }
        if let Some(bbox) = bounds {
            annotations.push(
                json!({"kind":"caption","bbox":bbox,"line_indices":indices,"line_bboxes":geometry}),
            );
        }
    }
    if !modified {
        return Ok(None);
    }
    let mut candidate = candidate.clone();
    candidate["annotations"] = Value::Array(annotations);
    Ok(Some(candidate))
}
