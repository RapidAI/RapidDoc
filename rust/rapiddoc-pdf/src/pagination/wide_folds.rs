//! 宽幅折页横向分页规划（与 Python `_pagination_wide_folds.py` 逐项对齐）。
//! 仅为单排、多个清晰竖向分隔的宽图规划折面；没有贯穿边缘或存在歧义布局时保持整页。

const EDGE_CONTRAST: i16 = 28;
pub const DEFAULT_MAX_ANALYSIS_PIXELS: usize = 12_000_000;
pub const DEFAULT_MAX_CANDIDATES: usize = 256;

fn median_u8(mut values: Vec<u8>) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_unstable();
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid] as f64
    } else {
        0.5 * (values[mid - 1] as f64 + values[mid] as f64)
    }
}

fn clear_sides(rgb: &[u8], width: usize, height: usize, left: usize, right: usize) -> bool {
    let margin = ((height as f64 * 0.004).round_ties_even() as usize).max(3);
    if left < margin || right + margin > width {
        return false;
    }
    let strips = [(left - margin, left), (right, right + margin)];
    let mid_col_offset = margin / 2;
    for (s_start, s_end) in strips {
        let strip_w = s_end - s_start;
        if strip_w == 0 {
            return false;
        }
        let mid_x = s_start + mid_col_offset;
        let mut ch = [
            Vec::with_capacity(height),
            Vec::with_capacity(height),
            Vec::with_capacity(height),
        ];
        for y in 0..height {
            let idx = (y * width + mid_x) * 3;
            ch[0].push(rgb[idx]);
            ch[1].push(rgb[idx + 1]);
            ch[2].push(rgb[idx + 2]);
        }
        let bg = [
            median_u8(std::mem::take(&mut ch[0])),
            median_u8(std::mem::take(&mut ch[1])),
            median_u8(std::mem::take(&mut ch[2])),
        ];
        if (bg[0] + bg[1] + bg[2]) / 3.0 < 160.0 {
            return false;
        }
        let mut row_gray = Vec::with_capacity(height);
        let mut ink = vec![false; height];
        let mut max_ptp = 0.0f64;
        for y in 0..height {
            let mut sum = [0.0f64; 3];
            let mut min_pix = f64::INFINITY;
            let mut max_pix = f64::NEG_INFINITY;
            let row_base = y * width;
            for x in s_start..s_end {
                let idx = (row_base + x) * 3;
                let r = rgb[idx] as f64;
                let g = rgb[idx + 1] as f64;
                let b = rgb[idx + 2] as f64;
                sum[0] += r;
                sum[1] += g;
                sum[2] += b;
                let m = (r + g + b) / 3.0;
                min_pix = min_pix.min(m);
                max_pix = max_pix.max(m);
            }
            max_ptp = max_ptp.max(max_pix - min_pix);
            let mean = [
                sum[0] / strip_w as f64,
                sum[1] / strip_w as f64,
                sum[2] / strip_w as f64,
            ];
            let max_diff = (mean[0] - bg[0])
                .abs()
                .max((mean[1] - bg[1]).abs())
                .max((mean[2] - bg[2]).abs());
            if max_diff > 55.0 {
                ink[y] = true;
            }
            row_gray.push((mean[0] + mean[1] + mean[2]) / 3.0);
        }
        for y in 1..height {
            if (row_gray[y] - row_gray[y - 1]).abs() > EDGE_CONTRAST as f64 {
                ink[y] = true;
            }
        }
        let ink_count = ink.iter().filter(|&&v| v).count();
        let inner_start = height / 6;
        let inner_end = height - height / 6;
        if (ink_count as f64 / height as f64) > 0.06
            || ink[inner_start..inner_end].iter().any(|&v| v)
            || max_ptp > 95.0
        {
            return false;
        }
    }
    true
}

fn array_split_ranges(len: usize, sections: usize) -> Vec<(usize, usize)> {
    let base = len / sections;
    let rem = len % sections;
    let mut ranges = Vec::with_capacity(sections);
    let mut start = 0;
    for i in 0..sections {
        let size = base + usize::from(i < rem);
        ranges.push((start, start + size));
        start += size;
    }
    ranges
}

/// 按高度分段统计强竖边，整组通过间距、内容和原像素检查后才返回水平切分点 `[0, x1, ..., width]`。
pub fn find_wide_folds(
    rgb: &[u8],
    width: usize,
    height: usize,
    max_pages: usize,
) -> Option<Vec<usize>> {
    find_wide_folds_with_limits(
        rgb,
        width,
        height,
        max_pages,
        DEFAULT_MAX_ANALYSIS_PIXELS,
        DEFAULT_MAX_CANDIDATES,
    )
}

pub fn find_wide_folds_with_limits(
    rgb: &[u8],
    width: usize,
    height: usize,
    max_pages: usize,
    max_analysis_pixels: usize,
    max_candidates: usize,
) -> Option<Vec<usize>> {
    if width < 2 || height == 0 || max_pages < 3 || rgb.len() != width.checked_mul(height)?.checked_mul(3)? {
        return None;
    }
    let rows = 768usize.min(height).min(max_analysis_pixels / width);
    if rows < 100 {
        return None;
    }
    let edge_w = width - 1;
    let mut edges = vec![false; rows * edge_w];
    for r in 0..rows {
        let y = if rows == 1 {
            0
        } else {
            ((r as f64) * ((height - 1) as f64) / ((rows - 1) as f64)).floor() as usize
        };
        let row_base = y * width;
        let mut prev_gray = {
            let idx = row_base * 3;
            (rgb[idx] as i16) / 4 + (rgb[idx + 1] as i16) / 2 + (rgb[idx + 2] as i16) / 4
        };
        let edge_row = &mut edges[r * edge_w..(r + 1) * edge_w];
        for x in 1..width {
            let idx = (row_base + x) * 3;
            let gray = (rgb[idx] as i16) / 4 + (rgb[idx + 1] as i16) / 2 + (rgb[idx + 2] as i16) / 4;
            edge_row[x - 1] = (gray - prev_gray).abs() > EDGE_CONTRAST;
            prev_gray = gray;
        }
    }

    let band_ranges = array_split_ranges(rows, 10);
    let mut band_votes = vec![0usize; edge_w];
    for (b_start, b_end) in band_ranges {
        let band_len = (b_end - b_start) as f64;
        if band_len <= 0.0 {
            continue;
        }
        let mut counts = vec![0usize; edge_w];
        for r in b_start..b_end {
            let row = &edges[r * edge_w..(r + 1) * edge_w];
            for (c, &e) in row.iter().enumerate() {
                if e {
                    counts[c] += 1;
                }
            }
        }
        for (c, cnt) in counts.into_iter().enumerate() {
            if (cnt as f64 / band_len) > 0.22 {
                band_votes[c] += 1;
            }
        }
    }

    let min_x = height as f64 * 0.28;
    let max_x = width as f64 - height as f64 * 0.28;
    let positions: Vec<usize> = band_votes
        .into_iter()
        .enumerate()
        .filter_map(|(c, votes)| {
            let pos = c + 1;
            (votes >= 7 && (pos as f64) > min_x && (pos as f64) < max_x).then_some(pos)
        })
        .collect();
    if positions.is_empty() || positions.len() > max_candidates {
        return None;
    }

    let group_gap = height as f64 * 0.012;
    let mut cuts = vec![0usize];
    let mut g_start = 0usize;
    while g_start < positions.len() {
        let mut g_end = g_start + 1;
        while g_end < positions.len() && ((positions[g_end] - positions[g_end - 1]) as f64) <= group_gap {
            g_end += 1;
        }
        let left = positions[g_start];
        let right = positions[g_end - 1];
        if ((right - left) as f64) <= group_gap && clear_sides(rgb, width, height, left, right) {
            cuts.push((left + right) / 2);
        }
        g_start = g_end;
    }
    if !(3..=max_pages).contains(&cuts.len()) {
        return None;
    }
    cuts.push(width);

    let spans: Vec<usize> = cuts.windows(2).map(|w| w[1] - w[0]).collect();
    let mut inner: Vec<usize> = spans[1..spans.len() - 1].to_vec();
    inner.sort_unstable();
    let pitch = if inner.len() % 2 == 1 {
        inner[inner.len() / 2] as f64
    } else {
        0.5 * (inner[inner.len() / 2 - 1] as f64 + inner[inner.len() / 2] as f64)
    };
    if !(0.32 * height as f64..=0.95 * height as f64).contains(&pitch) {
        return None;
    }
    let min_span = *spans.iter().min()? as f64;
    let max_span = *spans.iter().max()? as f64;
    if spans[1..spans.len() - 1]
        .iter()
        .any(|&s| (s as f64 - pitch).abs() > pitch * 0.06)
        || min_span < 0.85 * pitch
        || max_span > 1.5 * pitch
    {
        return None;
    }

    let panel_bands = array_split_ranges(rows, 5);
    let mut occupied = vec![false; rows];
    let inset = (pitch * 0.04) as usize;
    for w in cuts.windows(2) {
        let c_start = (w[0] + inset).min(edge_w);
        let c_end = w[1].saturating_sub(inset).min(edge_w);
        if c_start >= c_end {
            return None;
        }
        let body_w = c_end - c_start;
        let mut active_bands = 0usize;
        for &(b_start, b_end) in &panel_bands {
            let area = (b_end - b_start) * body_w;
            if area == 0 {
                continue;
            }
            let mut cnt = 0usize;
            for r in b_start..b_end {
                let row = &edges[r * edge_w + c_start..r * edge_w + c_end];
                let mut row_any = false;
                for &e in row {
                    if e {
                        cnt += 1;
                        row_any = true;
                    }
                }
                if row_any {
                    occupied[r] = true;
                }
            }
            if (cnt as f64 / area as f64) > 0.005 {
                active_bands += 1;
            }
        }
        if active_bands < 2 {
            return None;
        }
    }

    let active: Vec<usize> = occupied
        .into_iter()
        .enumerate()
        .filter_map(|(r, v)| v.then_some(r))
        .collect();
    if active.is_empty()
        || active
            .windows(2)
            .any(|w| ((w[1] - w[0]) as f64) > rows as f64 * 0.08)
    {
        return None;
    }
    Some(cuts)
}
