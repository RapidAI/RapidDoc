//! Grid-guided OCR, adapted from LynxTSR's ocr/grid.py. See LICENSE and NOTICE.
use crate::{
    preprocess,
    recognition_batch::Image,
    table_transformer::{Cell, Token},
};
use rapiddoc_core::Error;
use std::collections::BTreeSet;

mod formula_text;

type Rect = [usize; 4];

struct Picture {
    bgr: Vec<u8>,
    grey: Vec<u8>,
    width: usize,
    height: usize,
}

impl Picture {
    fn bounds(&self, bbox: [f64; 4]) -> Rect {
        [
            (bbox[0].floor() as usize).min(self.width),
            (bbox[1].floor() as usize).min(self.height),
            (bbox[2].ceil() as usize).min(self.width),
            (bbox[3].ceil() as usize).min(self.height),
        ]
    }

    fn ink(&self, [x0, y0, x1, y1]: Rect) -> Vec<bool> {
        if x0 >= x1 || y0 >= y1 {
            return Vec::new();
        }
        let rows = || (y0..y1).map(|y| &self.grey[y * self.width + x0..y * self.width + x1]);
        let mut histogram = [0usize; 256];
        for &pixel in rows().flatten() {
            histogram[pixel as usize] += 1;
        }
        let n = (x1 - x0) * (y1 - y0);
        let quantile = |index| {
            let mut count = 0;
            histogram
                .iter()
                .position(|size| {
                    count += size;
                    count > index
                })
                .unwrap()
        };
        let background = ((quantile((n - 1) / 2) + quantile(n / 2)) / 2) as u8;
        rows()
            .flatten()
            .map(|&pixel| pixel.abs_diff(background) > 40)
            .collect()
    }

    fn crop(&self, [x0, y0, x1, y1]: Rect) -> Image {
        let bgr = (y0..y1)
            .flat_map(|y| {
                let start = (y * self.width + x0) * 3;
                &self.bgr[start..start + (x1 - x0) * 3]
            })
            .copied()
            .collect();
        Image {
            bgr,
            width: x1 - x0,
            height: y1 - y0,
        }
    }
}

fn split(picture: &Picture, token: &Token, cells: &[Cell]) -> Vec<Rect> {
    let [left, top, right, bottom] = token.bbox;
    let height = bottom - top;
    if height <= 0. || right - left < 1.2 * height {
        return Vec::new();
    }
    let center_y = (top + bottom) / 2.;
    let edges = cells.iter().filter_map(|cell| {
        let [edge, y0, _, y1] = cell.bbox;
        (y0 <= center_y
            && center_y < y1
            && left + 0.3 * height < edge
            && edge < right - 0.3 * height)
            .then_some(edge)
    });
    let [x0, y0, x1, y1] = picture.bounds(token.bbox);
    if x0 >= x1 || y0 >= y1 {
        return Vec::new();
    }
    let inset = ((y1 - y0) as f64 * 0.12).round() as usize;
    let (a, b) = (y0 + inset, y1 - inset);
    let width = x1 - x0;
    let mut occupied = vec![false; width];
    for row in picture.ink([x0, a, x1, b]).chunks_exact(width) {
        for (column, &ink) in occupied.iter_mut().zip(row) {
            *column |= ink;
        }
    }
    let mut gaps = Vec::new();
    for edge in edges {
        let lo = ((edge - 0.35 * height).floor() as usize).max(x0);
        let hi = ((edge + 0.35 * height).ceil() as usize + 1).min(x1);
        let free = (lo..hi).filter(|&x| !occupied[x - x0]);
        let left = free.clone().take_while(|&x| x as f64 <= edge).last();
        let right = free.clone().find(|&x| x as f64 >= edge);
        if let (Some(l), Some(r)) = (left.or(right), right.or(left)) {
            gaps.push((l, r));
        }
    }
    if gaps.is_empty() {
        return Vec::new();
    }
    gaps.sort_unstable();
    let mut start = x0;
    let mut pieces = Vec::new();
    for (end, next) in gaps.into_iter().chain([(x1, x1)]) {
        if end.saturating_sub(start) as f64 > 0.15 * height
            && picture.ink([start, a, end, b]).contains(&true)
        {
            pieces.push([start, y0, end, y1]);
        }
        start = start.max(next);
    }
    pieces
}

// Remove small components and fragments hugging the cell edge. Return the
// remaining component extents, so rows of dots can be rejected individually.
fn components(ink: &mut [bool], width: usize, height: usize) -> Vec<Rect> {
    let mut visited = vec![false; ink.len()];
    let mut remaining = Vec::new();
    let mut component = Vec::new();
    for seed in 0..ink.len() {
        if !ink[seed] || visited[seed] {
            continue;
        }
        visited[seed] = true;
        component.clear();
        component.push(seed);
        let (mut min_x, mut min_y, mut max_x, mut max_y) =
            (seed % width, seed / width, seed % width, seed / width);
        let mut index = 0;
        while let Some(&pixel) = component.get(index) {
            index += 1;
            let (x, y) = (pixel % width, pixel / width);
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
            for ny in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                    let neighbour = ny * width + nx;
                    if ink[neighbour] && !visited[neighbour] {
                        visited[neighbour] = true;
                        component.push(neighbour);
                    }
                }
            }
        }
        let touch = min_x == 0 || min_y == 0 || max_x + 1 == width || max_y + 1 == height;
        if component.len() < 4 || (touch && (max_x - min_x < 2 || max_y - min_y < 2)) {
            for &pixel in &component {
                ink[pixel] = false;
            }
        } else {
            remaining.push([min_x, min_y, max_x + 1, max_y + 1]);
        }
    }
    remaining
}

fn empty_lines(picture: &Picture, cell: &Cell, text_height: Option<f64>) -> Vec<Rect> {
    let [x0, y0, x1, y1] = cell.bbox.map(|v| v.round_ties_even() as usize);
    let (x0, y0) = (x0 + 1, y0 + 1);
    let (x1, y1) = (
        x1.saturating_sub(1).min(picture.width),
        y1.saturating_sub(1).min(picture.height),
    );
    let (width, height) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
    if width < 4 || height < 5 {
        return Vec::new();
    }
    let mut ink = picture.ink([x0, y0, x1, y1]);
    if !ink.contains(&true) {
        return Vec::new();
    }
    let mut columns = vec![0; width];
    for row in ink.chunks_exact_mut(width) {
        if row.iter().filter(|&&v| v).count() * 10 > width * 7 {
            row.fill(false);
        }
        for (count, &pixel) in columns.iter_mut().zip(row.iter()) {
            *count += usize::from(pixel);
        }
    }
    for row in ink.chunks_exact_mut(width) {
        for (pixel, &count) in row.iter_mut().zip(&columns) {
            if count * 10 > height * 7 {
                *pixel = false;
            }
        }
    }
    let mut blobs = components(&mut ink, width, height);
    blobs.sort_unstable_by_key(|rect| rect[1]);
    let mut lines = Vec::new();
    let mut start = 0;
    while let Some(&[mut left, top, mut right, mut bottom]) = blobs.get(start) {
        let mut end = start + 1;
        while let Some(&[l, _, r, b]) = blobs.get(end).filter(|rect| rect[1] <= bottom + 1) {
            left = left.min(l);
            right = right.max(r);
            bottom = bottom.max(b);
            end += 1;
        }
        let (w, h) = (right - left, bottom - top);
        let largest = blobs[start..end]
            .iter()
            .map(|b| (b[2] - b[0]).max(b[3] - b[1]))
            .max()
            .unwrap();
        let dots = text_height.is_some_and(|th| {
            (largest as f64) < 0.35 * th && !(end - start == 1 && w as f64 >= 0.6 * th)
        });
        if w >= 2 && h >= 2 && w.max(h) >= 4 && !dots {
            let pad = ((h as f64 * 0.25).round_ties_even() as usize).max(2);
            let pad_y = if h < 5 { pad.max(5) } else { pad };
            lines.push([
                (x0 + left).saturating_sub(pad).max(x0),
                (y0 + top).saturating_sub(pad_y).max(y0),
                (x0 + right + pad).min(x1),
                (y0 + bottom + pad_y).min(y1),
            ]);
        }
        start = end;
    }
    lines
}

fn recognize(
    picture: &Picture,
    regions: &[Rect],
    read: &mut impl FnMut(&[Image]) -> Result<Vec<(String, f64)>, Error>,
) -> Result<Vec<(String, f64)>, Error> {
    let mut output = Vec::with_capacity(regions.len());
    for batch in regions.chunks(6) {
        let images = batch
            .iter()
            .map(|&rect| picture.crop(rect))
            .collect::<Vec<_>>();
        let result = read(&images)?;
        if result.len() != batch.len() {
            return Err(super::invalid("Unexpected table OCR result count"));
        }
        output.extend(result);
    }
    Ok(output)
}

fn accepted(text: &str, score: f64) -> bool {
    score >= 0.5 && !text.trim().is_empty()
}

/// Reuse OCR already attached to the grid. Only pass split fragments and ink
/// in otherwise empty cells to the configured recognizer.
pub fn refine_cell_text(
    png: &[u8],
    cells: &mut [Cell],
    tokens: &[Token],
    protected: &[String],
    mut read: impl FnMut(&[Image]) -> Result<Vec<(String, f64)>, Error>,
) -> Result<(), Error> {
    let (bgr, width, height) = preprocess::decode_png(png, 16_000_000)?;
    let grey = bgr
        .chunks_exact(3)
        .map(|p| {
            ((1868 * u32::from(p[0]) + 9617 * u32::from(p[1]) + 4899 * u32::from(p[2]) + 8192)
                >> 14) as u8
        })
        .collect();
    let picture = Picture {
        bgr,
        grey,
        width,
        height,
    };
    let owner = |rect: Rect| {
        let (x, y) = (
            (rect[0] + rect[2]) as f64 / 2.,
            (rect[1] + rect[3]) as f64 / 2.,
        );
        cells.iter().position(|cell| {
            let [x0, y0, x1, y1] = cell.bbox;
            x0 <= x && x < x1 && y0 <= y && y < y1
        })
    };

    let mut replaced = BTreeSet::new();
    let mut ranges = Vec::new();
    let mut regions = Vec::new();
    let mut targets = Vec::new();
    let mut heights = Vec::new();
    for (i, token) in tokens.iter().enumerate() {
        let [x0, y0, x1, y1] = token.bbox;
        let h = y1 - y0;
        if h > 0. && x1 - x0 >= 0.6 * h {
            heights.push(h);
        }
        if protected.contains(&token.text)
            || token.text.contains('$')
            || token.text.contains("<img")
        {
            continue;
        }
        let pieces = split(&picture, token, cells);
        let owners: Option<Vec<_>> = pieces.iter().copied().map(owner).collect();
        if let Some(owners) = owners.filter(|owners| owners.windows(2).any(|p| p[0] != p[1])) {
            let start = regions.len();
            regions.extend(pieces);
            targets.extend(owners);
            ranges.push((i, start..regions.len()));
        }
    }
    let split_results = recognize(&picture, &regions, &mut read)?;
    let mut text_tokens = tokens.to_vec();
    let mut assigned: Vec<Vec<usize>> = cells.iter().map(|cell| cell.spans.clone()).collect();
    let mut source_indices: Vec<_> = (0..tokens.len()).collect();
    for (source, range) in ranges {
        if !split_results[range.clone()]
            .iter()
            .all(|(text, score)| accepted(text, *score))
        {
            continue;
        }
        replaced.insert(source);
        for i in range {
            let (text, confidence) = &split_results[i];
            assigned[targets[i]].push(text_tokens.len());
            source_indices.push(source);
            text_tokens.push(Token {
                bbox: regions[i].map(|v| v as f64),
                text: text.trim().into(),
                confidence: *confidence,
                ..tokens[source].clone()
            });
        }
    }
    for indices in &mut assigned {
        indices.retain(|i| !replaced.contains(i));
    }

    heights.sort_by(f64::total_cmp);
    let n = heights.len();
    let text_height = (n >= 3).then(|| (heights[(n - 1) / 2] + heights[n / 2]) / 2.);
    regions.clear();
    targets.clear();
    for (i, cell) in cells.iter().enumerate() {
        if assigned[i]
            .iter()
            .any(|&j| !text_tokens[j].text.trim().is_empty())
        {
            continue;
        }
        for rect in empty_lines(&picture, cell, text_height) {
            regions.push(rect);
            targets.push(i);
        }
    }
    for ((text, score), (rect, i)) in recognize(&picture, &regions, &mut read)?
        .into_iter()
        .zip(regions.into_iter().zip(targets))
    {
        if accepted(&text, score) {
            assigned[i].push(text_tokens.len());
            text_tokens.push(Token {
                bbox: rect.map(|v| v as f64),
                text: text.trim().into(),
                confidence: score,
                block_num: 0,
                line_num: 0,
                span_num: 0,
            });
        }
    }
    // Keep the geometry, split decisions and existing OCR batches unchanged.
    let mut labels = Vec::new();
    let mut crops = Vec::new();
    for (i, token) in text_tokens.iter_mut().take(tokens.len()).enumerate() {
        if !token.text.starts_with('$') || !protected.contains(&token.text) {
            continue;
        }
        if let Some(number) = formula_text::join_digits(&token.text) {
            token.text = number;
        } else if labels.len() < 32 {
            if let Some(label) = formula_text::label(&token.text) {
                let rect = picture.bounds(token.bbox);
                let w = rect[2].saturating_sub(rect[0]);
                let h = rect[3].saturating_sub(rect[1]);
                if w >= 4 && h >= 4 && w <= 32 * h && w * h <= 128_000 {
                    labels.push((i, label));
                    crops.push(rect);
                }
            }
        }
    }
    if !crops.is_empty() {
        let readings = recognize(&picture, &crops, &mut read)?;
        for ((i, label), (text, confidence)) in labels.into_iter().zip(readings) {
            if formula_text::confirmed(&label, text.trim(), confidence) {
                text_tokens[i].text = text.trim().to_owned();
            }
        }
    }
    for (cell, indices) in cells.iter_mut().zip(assigned) {
        cell.text = super::grid::order_text(&indices, &text_tokens);
        cell.spans = indices
            .iter()
            .filter_map(|&i| source_indices.get(i).copied())
            .collect();
        cell.spans.sort_unstable();
        cell.spans.dedup();
    }
    Ok(())
}
