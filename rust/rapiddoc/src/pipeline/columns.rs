//! Separate native PDF lines at layout-confirmed gutters before OCR planning.
use serde_json::{json, Value};
type Rect = [f64; 4];

fn bbox(item: &Value) -> Option<Rect> {
    let b = &item["bbox"];
    Some([
        b[0].as_f64()?,
        b[1].as_f64()?,
        b[2].as_f64()?,
        b[3].as_f64()?,
    ])
}

fn union(a: Rect, b: Rect) -> Rect {
    [
        a[0].min(b[0]),
        a[1].min(b[1]),
        a[2].max(b[2]),
        a[3].max(b[3]),
    ]
}

fn visible(c: &Value) -> bool {
    c["char"].as_str().is_some_and(|v| !v.trim().is_empty())
}

fn split(line: &Value, regions: &[Rect]) -> Option<Vec<Value>> {
    let [x, y, r, b] = bbox(line)?;
    let h = b - y;
    if line["rotation"].as_f64().unwrap_or(0.) != 0. || h <= 0. || r - x < 3. * h {
        return None;
    }
    let cy = (y + b) / 2.;
    let owners: Vec<_> = regions
        .iter()
        .filter(|a| a[1] <= cy && cy <= a[3] && a[0] < r && a[2] > x)
        .collect();
    if !disjoint(&owners) {
        return None;
    }
    let spans = line["spans"].as_array()?;
    let glyphs: Vec<_> = spans
        .iter()
        .filter_map(|s| s["chars"].as_array())
        .flatten()
        .enumerate()
        .filter(|(_, c)| visible(c))
        .map(|(i, c)| Some((i, bbox(c)?)))
        .collect::<Option<_>>()?;
    let mut cuts = vec![0];
    for i in 1..glyphs.len() {
        let (left, right) = (glyphs[i - 1].1, glyphs[i].1);
        if right[0] - left[2] >= 2. * h
            && owners.iter().any(|a| {
                a[0] <= left[0]
                    && a[2] >= left[2]
                    && owners
                        .iter()
                        .any(|b| a[2] < b[0] && b[0] <= right[0] && b[2] >= right[2])
            })
        {
            cuts.push(i);
        }
    }
    if cuts.len() == 1 {
        return None;
    }
    cuts.push(glyphs.len());
    let mut parts = Vec::new();
    for pair in cuts.windows(2) {
        let group = &glyphs[pair[0]..pair[1]];
        let (lo, hi) = (group.first()?.0, group.last()?.0 + 1);
        let bounds = group.iter().map(|g| g.1).reduce(union)?;
        let center = (bounds[0] + bounds[2]) / 2.;
        if !owners.iter().any(|b| b[0] <= center && center <= b[2]) {
            return None;
        }
        let mut offset = 0;
        let mut pieces = Vec::new();
        for span in spans {
            let chars = span["chars"].as_array()?;
            let start = lo.saturating_sub(offset);
            let end = hi.saturating_sub(offset).min(chars.len());
            offset += chars.len();
            if start >= end {
                continue;
            }
            let slice = &chars[start..end];
            let mut part = span.clone();
            let ink = slice
                .iter()
                .filter(|c| visible(c))
                .filter_map(bbox)
                .reduce(union)
                .or_else(|| slice.iter().filter_map(bbox).reduce(union))?;
            part["bbox"] = json!(ink);
            part["text"] = Value::String(slice.iter().filter_map(|c| c["char"].as_str()).collect());
            part["char_start_idx"] = slice.first()?["char_idx"].clone();
            part["char_end_idx"] = slice.last()?["char_idx"].clone();
            part["chars"] = Value::Array(slice.to_vec());
            pieces.push(part);
        }
        parts.push(json!({"spans":pieces,"bbox":bounds,"rotation":0.0}));
    }
    Some(parts)
}

fn disjoint(boxes: &[&Rect]) -> bool {
    boxes.len() >= 2
        && boxes.iter().map(|b| b[2]).fold(f64::INFINITY, f64::min)
            < boxes.iter().map(|b| b[0]).fold(f64::NEG_INFINITY, f64::max)
}

pub(crate) fn separate(page: &mut Value, model: &Value, scale: f64) {
    let Some(dets) = model["layout_dets"].as_array() else {
        return;
    };
    let regions: Vec<_> = dets
        .iter()
        .filter(|d| matches!(d["category_id"].as_i64(), Some(0 | 1)))
        .filter_map(|d| {
            d["poly"]
                .as_array()?
                .chunks_exact(2)
                .filter_map(|p| {
                    let (x, y) = (p[0].as_f64()? / scale, p[1].as_f64()? / scale);
                    Some([x, y, x, y])
                })
                .reduce(union)
        })
        .collect();
    if !disjoint(&regions.iter().collect::<Vec<_>>()) {
        return;
    }
    let Some(blocks) = page["blocks"].as_array_mut() else {
        return;
    };
    for block in blocks {
        let Some(lines) = block["lines"].as_array_mut() else {
            continue;
        };
        for i in (0..lines.len()).rev() {
            if let Some(parts) = split(&lines[i], &regions) {
                lines.splice(i..=i, parts);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Value {
        let chars: Vec<_> = "AB 中 文"
            .chars()
            .zip([0, 5, 56, 65, 70, 75])
            .enumerate()
            .map(|(i, (c, x))| json!({"char":c,"char_idx":i,"bbox":[x,0,x+5,10]}))
            .collect();
        json!({"bbox":[0,0,80,10],"rotation":0,
            "spans":[{"chars":chars,"text":"AB 中 文","font":{"size":10}}]})
    }

    #[test]
    fn preserves_text_and_metadata() {
        let parts = split(&sample(), &[[0., 0., 12., 10.], [63., 0., 82., 10.]]).unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["spans"][0]["text"], "AB");
        let span = &parts[1]["spans"][0];
        assert_eq!(span["text"], "中 文");
        assert_eq!(span["font"]["size"], 10);
        assert_eq!(span["char_start_idx"], 3);
        assert_eq!(span["char_end_idx"], 5);
    }

    #[test]
    fn ignores_single_block_and_rotated_line() {
        let mut line = sample();
        assert!(split(&line, &[[0., 0., 82., 10.]]).is_none());
        line["rotation"] = json!(90);
        assert!(split(&line, &[[0., 0., 12., 10.], [63., 0., 82., 10.]]).is_none());
    }
}
