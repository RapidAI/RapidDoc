//! Identify printed labels from PDF text and isolate them in recognition pixels.
use super::*;
use rapiddoc_core::pillow_resize::Rgb;
use rapiddoc_native::text_boundary::python_space;
use std::sync::LazyLock;

type Bounds = [f64; 4];
type Number = (String, Bounds);

fn bounds(value: &Value) -> Option<Bounds> {
    let [a, b, c, d] = value.as_array()?.as_slice() else {
        return None;
    };
    Some([a.as_f64()?, b.as_f64()?, c.as_f64()?, d.as_f64()?])
}

fn items(value: &Value) -> &[Value] {
    value.as_array().map(Vec::as_slice).unwrap_or_default()
}

fn scale_box(b: Bounds, sx: f64, sy: f64) -> Bounds {
    [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
}

fn numbers(page: &Page) -> Vec<Number> {
    static LABEL: LazyLock<regex::Regex> =
        LazyLock::new(|| regex::Regex::new(r"\(([0-9]{1,4}(?:\.[0-9]{1,4}){0,2})\)").unwrap());
    let facts = &page.facts;
    if facts["rotation"].as_i64().unwrap_or(0) != 0
        || matches!(facts["rotate_label"].as_str(), Some("90" | "270"))
    {
        return vec![];
    }
    let (Some(w), Some(h)) = (facts["size"][0].as_f64(), facts["size"][1].as_f64()) else {
        return vec![];
    };
    if w <= 0. || h <= 0. {
        return vec![];
    }
    let (sx, sy) = (page.image.width as f64 / w, page.image.height as f64 / h);
    let mut result = vec![];
    for line in items(&facts["blocks"])
        .iter()
        .flat_map(|b| items(&b["lines"]))
    {
        if line["rotation"].as_f64().unwrap_or(0.) != 0. {
            continue;
        }
        let chars = items(&line["spans"])
            .iter()
            .flat_map(|s| items(&s["chars"]))
            .filter(|c| {
                c["char"]
                    .as_str()
                    .is_some_and(|t| !t.trim_matches(python_space).is_empty())
            })
            .collect::<Vec<_>>();
        let mut text = String::new();
        let mut offsets = vec![0];
        for value in &chars {
            text.extend(value["char"].as_str().unwrap().chars().map(|c| {
                if ('\u{ff01}'..='\u{ff5e}').contains(&c) {
                    char::from_u32(c as u32 - 0xfee0).unwrap()
                } else {
                    c
                }
            }));
            offsets.push(text.len());
        }
        if text.chars().count() != chars.len() {
            continue;
        }
        for captures in LABEL.captures_iter(&text) {
            let marker = captures.get(0).unwrap();
            if marker.start() != 0 && marker.end() != text.len() {
                continue;
            }
            let start = offsets.binary_search(&marker.start()).unwrap();
            let end = offsets.binary_search(&marker.end()).unwrap();
            let Some(b) = chars[start..end]
                .iter()
                .map(|c| bounds(&c["bbox"]))
                .reduce(|a, b| {
                    let (a, b) = (a?, b?);
                    Some([
                        a[0].min(b[0]),
                        a[1].min(b[1]),
                        a[2].max(b[2]),
                        a[3].max(b[3]),
                    ])
                })
                .flatten()
            else {
                continue;
            };
            let em = b[3] - b[1];
            let width = b[2] - b[0];
            if width <= 0.
                || width > 4. * em
                || start > 0
                    && bounds(&chars[start - 1]["bbox"]).is_none_or(|p| b[0] - p[2] < 0.25 * em)
                || end < chars.len()
                    && bounds(&chars[end]["bbox"]).is_none_or(|n| n[0] - b[2] < 0.25 * em)
            {
                continue;
            }
            result.push((captures[1].to_owned(), scale_box(b, sx, sy)));
        }
    }
    result
}

fn mask(image: &Rgb, crop: Bounds, numbers: &[Number]) -> Option<(Rgb, String)> {
    let [x0, y0, x1, y1] = crop;
    let mut candidates = numbers.iter().filter(|(_, [l, t, r, b])| {
        let em = b - t;
        *l >= x0 - 2.
            && *r <= x1 + 2.
            && *t >= y0 - 2.
            && *b <= y1 + 2.
            && (l - x0).abs().min((x1 - r).abs()) <= 0.5 * em
            && r - l <= 0.35 * (x1 - x0)
    });
    let (label, [l, t, r, b]) = candidates.next()?;
    if candidates.next().is_some() {
        return None;
    }
    let l = (l.floor() - x0 - 1.) as usize;
    let t = (t.floor() - y0 - 1.) as usize;
    let r = ((r.ceil() - x0 + 1.) as usize).min(image.w);
    let b = ((b.ceil() - y0 + 1.) as usize).min(image.h);
    if l >= r || t >= b {
        return None;
    }
    let ink = |l, t, r, b| {
        (t..b).any(|y| {
            image.data[(y * image.w + l) * 3..(y * image.w + r) * 3]
                .iter()
                .any(|&p| p < 230)
        })
    };
    let (ll, tt) = (l.saturating_sub(2), t.saturating_sub(2));
    let (rr, bb) = ((r + 2).min(image.w), (b + 2).min(image.h));
    let body = if l < image.w - r {
        (r, image.w)
    } else {
        (0, l)
    };
    if !ink(l, t, r, b)
        || !ink(body.0, 0, body.1, image.h)
        || ink(ll, tt, rr, t)
        || ink(ll, b, rr, bb)
        || ink(ll, t, l, b)
        || ink(r, t, rr, b)
    {
        return None;
    }
    let mut data = image.data.clone();
    for y in t..b {
        data[(y * image.w + l) * 3..(y * image.w + r) * 3].fill(255);
    }
    Some((
        Rgb {
            data,
            w: image.w,
            h: image.h,
        },
        label.clone(),
    ))
}

fn trim_prose(image: &mut Rgb, crop: Bounds, lines: &[Bounds]) {
    let [x0, y0, x1, y1] = crop;
    for &[left, top, right, bottom] in lines {
        if !(y0 + 0.75 * (y1 - y0) < top
            && top < y1
            && y1 < bottom
            && x1.min(right) - x0.max(left) >= 0.8 * (x1 - x0))
        {
            continue;
        }
        let row = (top.floor() - y0) as usize;
        let stride = image.w * 3;
        let ink = |from, to| {
            image.data[from * stride..to * stride]
                .iter()
                .any(|&p| p < 230)
        };
        if row > 0
            && ink(image.h.saturating_sub(2), image.h)
            && !ink(row - 1, (row + 2).min(image.h))
            && ink(0, row)
        {
            image.data.truncate(row * stride);
            image.h = row;
            break;
        }
    }
}

pub(super) fn prose_lines(blocks: &Value, w: u32, h: u32) -> Vec<Bounds> {
    items(blocks)
        .iter()
        .filter(|b| b["type"] == "text" && b["angle"].as_i64().unwrap_or(0) == 0)
        .filter_map(|b| {
            items(&b["lines"])
                .first()
                .and_then(|line| bounds(&line["bbox"]))
        })
        .map(|b| scale_box(b, w as f64, h as f64))
        .collect()
}

pub(super) fn prepare(page: &mut Page) {
    let numbers = numbers(page);
    if numbers.is_empty() {
        return;
    }
    for task in items(&page.plan["formulas"]) {
        let index = task["layout_index"].as_u64().unwrap() as usize;
        if page.plan["model"]["layout_dets"][index]["native_display_formula"] != true {
            continue;
        }
        let Some(source) = task["source"].as_str() else {
            continue;
        };
        let Some(image) = page.formula_pixels.get_mut(source) else {
            continue;
        };
        let Some(crop) = task["useful_list"].as_array().and_then(|v| v.get(2..6)) else {
            continue;
        };
        let [Some(x0), Some(y0), Some(x1), Some(y1)] = std::array::from_fn(|i| crop[i].as_f64())
        else {
            continue;
        };
        let crop = [x0, y0, x1, y1];
        if let Some((mut masked, label)) = mask(image, crop, &numbers) {
            trim_prose(&mut masked, crop, &page.formula_prose);
            let original = std::mem::replace(image, masked);
            page.formula_numbers
                .insert(source.to_owned(), (label, original));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ink(image: &mut Rgb, x: std::ops::Range<usize>, y: std::ops::Range<usize>) {
        for row in y {
            image.data[(row * image.w + x.start) * 3..(row * image.w + x.end) * 3].fill(0);
        }
    }

    #[test]
    fn isolated_left_number_is_removed_without_touching_formula() {
        let mut original = Rgb {
            data: vec![255; 120 * 50 * 3],
            w: 120,
            h: 50,
        };
        ink(&mut original, 3..23, 12..24);
        ink(&mut original, 55..95, 10..38);
        let crop = [0., 0., 120., 50.];
        let numbers = [("15.19".to_owned(), [2., 10., 24., 26.])];
        let (masked, tag) = mask(&original, crop, &numbers).unwrap();
        assert_eq!(tag, "15.19");
        for (after, before) in masked
            .data
            .chunks_exact(360)
            .zip(original.data.chunks_exact(360))
        {
            assert!(after[..75].iter().all(|&p| p == 255));
            assert_eq!(after[75..], before[75..]);
        }
        ink(&mut original, 25..55, 18..19);
        assert!(mask(&original, crop, &numbers).is_none());
    }

    #[test]
    fn trailing_prose_is_trimmed_only_across_a_blank_gap() {
        let mut image = Rgb {
            data: vec![255; 120 * 50 * 3],
            w: 120,
            h: 50,
        };
        ink(&mut image, 5..90, 4..34);
        ink(&mut image, 5..90, 46..50);
        let crop = [0., 0., 120., 50.];
        let lines = [[4., 41., 118., 58.]];
        ink(&mut image, 10..11, 40..41);
        trim_prose(&mut image, crop, &lines);
        assert_eq!(image.h, 50);
        image.data[(40 * 120 + 10) * 3..(40 * 120 + 11) * 3].fill(255);
        trim_prose(&mut image, crop, &lines);
        assert_eq!((image.h, image.data.len()), (41, 120 * 41 * 3));
    }
}
