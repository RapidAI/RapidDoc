//! PP-DocLayoutV4 整页透视/倾斜/剪切矫正与四角点投影（与 Python `rectify.py` 逐项对齐）。
//! 纯 Rust 双线性重采样，不依赖 OpenCV，可直接供 Rust SDK 与 WASM 复用。

pub const DEFAULT_CONF_THRESH: f64 = 0.9;
pub const DEFAULT_MIN_ROLL: f64 = 2.0;
pub const DEFAULT_MIN_SHEAR: f64 = 2.0;
pub const DEFAULT_MIN_KEYSTONE: f64 = 2.0;
const MIN_DENOM: f64 = 0.15;
const MAX_TILT: f64 = 1.5;
const MAX_RECTIFIED_SIDE: usize = 4096;
const ALIGNED_LAYOUT_DEG: f64 = 0.5;
const MIN_EDGE_SPAN: f64 = 0.08;
const MIN_PERSPECTIVE_DEG: f64 = 1.0;

pub const EXCLUDED_MODERATION_LABELS: &[&str] = &[
    "image",
    "chart",
    "header_image",
    "footer_image",
    "seal",
    "inline_formula",
];

pub type Mat3 = [[f64; 3]; 3];
pub type Quad = [[f64; 2]; 4];

#[derive(Debug, Clone)]
pub struct PageCorrection {
    pub homography: Option<Mat3>,
    pub rot90_k: u8,
    pub shear_dominant: bool,
}

#[derive(Debug, Clone)]
pub struct RectifiedRgb {
    pub rgb: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub matrix: Mat3,
    pub correction: PageCorrection,
    pub scale_ratio: f64,
}

pub fn eye3() -> Mat3 {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

pub fn mat3_mul(a: Mat3, b: Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

pub fn mat3_inv(m: Mat3) -> Option<Mat3> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let inv = [
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ];
    if inv.iter().flatten().all(|v| v.is_finite()) {
        Some(inv)
    } else {
        None
    }
}

fn mat3_allclose_eye(m: Mat3) -> bool {
    let id = eye3();
    for r in 0..3 {
        for c in 0..3 {
            if (m[r][c] - id[r][c]).abs() > 1e-8 + 1e-5 * id[r][c].abs() {
                return false;
            }
        }
    }
    true
}

pub fn split_roll(roll: f64) -> (i32, f64) {
    let n = (roll / 90.0).round_ties_even() as i32;
    (n.rem_euclid(4), roll - 90.0 * n as f64)
}

pub fn keystone_deg(width: usize, height: usize, kx: f64, ky: f64) -> f64 {
    if width == 0 || height == 0 {
        return 0.0;
    }
    let (w, h) = (width as f64, height as f64);
    (kx.abs() * h / (2.0 * w))
        .atan()
        .max((ky.abs() * w / (2.0 * h)).atan())
        .to_degrees()
}

fn unpack(warp: &[f32]) -> (f64, f64, f64, f64, f64) {
    let get = |i: usize| warp.get(i).copied().map(f64::from).unwrap_or(0.0);
    (get(0), get(1), get(2), get(3), get(4))
}

pub fn build_page_homography(
    width: usize,
    height: usize,
    warp: &[f32],
    min_roll: f64,
    min_shear: f64,
    min_tilt: f64,
) -> Option<Mat3> {
    if width == 0 || height == 0 || warp.len() < 2 {
        return None;
    }
    let (w, h) = (width as f64, height as f64);
    let (roll, _, shear, mut kx, mut ky) = unpack(warp);
    let side = w.max(h);
    let mut m = eye3();
    let max_k = kx.abs().max(ky.abs());
    if min_tilt <= max_k && max_k <= MAX_TILT {
        let half = 0.5 * (kx.abs() + ky.abs());
        if 1.0 - half < MIN_DENOM {
            let factor = (1.0 - MIN_DENOM) / half;
            kx *= factor;
            ky *= factor;
        }
        m[2][0] = kx / side;
        m[2][1] = ky / side;
    }
    if roll.abs() >= min_roll {
        let angle = roll.to_radians();
        let (c, s) = (angle.cos(), angle.sin());
        m = mat3_mul([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], m);
    }
    if shear.abs() >= min_shear {
        let sh = shear.to_radians().tan();
        m = mat3_mul([[1.0, sh, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], m);
    }
    if mat3_allclose_eye(m) {
        return None;
    }
    let (out_w, out_h) = if split_roll(roll).0 % 2 != 0 {
        (h, w)
    } else {
        (w, h)
    };
    let sq_in = [[side / w, 0.0, 0.0], [0.0, side / h, 0.0], [0.0, 0.0, 1.0]];
    let sq_out_inv = [[out_w / side, 0.0, 0.0], [0.0, out_h / side, 0.0], [0.0, 0.0, 1.0]];
    let ctr = [[1.0, 0.0, -side * 0.5], [0.0, 1.0, -side * 0.5], [0.0, 0.0, 1.0]];
    let ctr_inv = [[1.0, 0.0, side * 0.5], [0.0, 1.0, side * 0.5], [0.0, 0.0, 1.0]];
    Some(mat3_mul(
        sq_out_inv,
        mat3_mul(ctr_inv, mat3_mul(m, mat3_mul(ctr, sq_in))),
    ))
}

pub fn plan_page_correction(width: usize, height: usize, warp: &[f32]) -> Option<PageCorrection> {
    if warp.len() < 2 || !warp.iter().all(|v| v.is_finite()) {
        return None;
    }
    let (roll, conf, shear, kx, ky) = unpack(warp);
    if !(DEFAULT_CONF_THRESH..=1.0).contains(&conf) {
        return None;
    }
    let (q, residual) = split_roll(roll);
    let rot90_k = (-q).rem_euclid(4) as u8;
    let strong_roll_or_tilt =
        residual.abs() >= DEFAULT_MIN_ROLL || keystone_deg(width, height, kx, ky) >= DEFAULT_MIN_KEYSTONE;
    if strong_roll_or_tilt || shear.abs() >= DEFAULT_MIN_SHEAR {
        if let Some(matrix) = build_page_homography(width, height, warp, 0.0, 0.0, 0.0) {
            return Some(PageCorrection {
                homography: Some(matrix),
                rot90_k,
                shear_dominant: !strong_roll_or_tilt,
            });
        }
    }
    if q != 0 {
        Some(PageCorrection {
            homography: None,
            rot90_k,
            shear_dominant: false,
        })
    } else {
        None
    }
}

pub fn transform_point_projective(p: [f64; 2], m: Mat3) -> Option<[f64; 2]> {
    let x = m[0][0] * p[0] + m[0][1] * p[1] + m[0][2];
    let y = m[1][0] * p[0] + m[1][1] * p[1] + m[1][2];
    let d = m[2][0] * p[0] + m[2][1] * p[1] + m[2][2];
    if !d.is_finite() || d <= 1e-6 {
        return None;
    }
    let px = x / d;
    let py = y / d;
    (px.is_finite() && py.is_finite()).then_some([px, py])
}

pub fn transform_quad_projective(quad: Quad, m: Mat3) -> Option<Quad> {
    Some([
        transform_point_projective(quad[0], m)?,
        transform_point_projective(quad[1], m)?,
        transform_point_projective(quad[2], m)?,
        transform_point_projective(quad[3], m)?,
    ])
}

fn quad_area(q: Quad) -> f64 {
    let mut sum = 0.0;
    for i in 0..4 {
        let j = (i + 1) % 4;
        sum += q[i][0] * q[j][1] - q[i][1] * q[j][0];
    }
    0.5 * sum.abs()
}

fn edge_angle(dx: f64, dy: f64) -> f64 {
    let (ax, ay) = (dx.abs(), dy.abs());
    ax.min(ay).atan2(ax.max(ay))
}

fn mean_axis_angle(edges: &[[f64; 2]], weights: &[f64]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (&[dx, dy], &w) in edges.iter().zip(weights) {
        num += edge_angle(dx, dy) * w;
        den += w;
    }
    if den <= 0.0 {
        0.0
    } else {
        (num / den).to_degrees()
    }
}

fn quad_edges(quads: &[Quad]) -> (Vec<[f64; 2]>, Vec<f64>) {
    let mut edges = Vec::with_capacity(quads.len() * 4);
    let mut weights = Vec::with_capacity(quads.len() * 4);
    for q in quads {
        for i in 0..4 {
            let j = (i + 1) % 4;
            let dx = q[j][0] - q[i][0];
            let dy = q[j][1] - q[i][1];
            edges.push([dx, dy]);
            weights.push(dx.hypot(dy));
        }
    }
    (edges, weights)
}

fn would_skew_aligned_layout(
    quads: &[Quad],
    warped: &[Quad],
    width: usize,
    height: usize,
    shear_dominant: bool,
) -> bool {
    let (edges, weights) = quad_edges(quads);
    let before = mean_axis_angle(&edges, &weights);
    if before > ALIGNED_LAYOUT_DEG {
        return false;
    }
    let (projected, _) = quad_edges(warped);
    if mean_axis_angle(&projected, &weights) <= before {
        return false;
    }
    if shear_dominant {
        let (w, h) = (width as f64, height as f64);
        let mut vert_proj = Vec::new();
        let mut vert_orig = Vec::new();
        let mut vert_weights = Vec::new();
        for ((&e, &p), &wt) in edges.iter().zip(&projected).zip(&weights) {
            let span = (e[0] / w).hypot(e[1] / h);
            if p[1].abs() > p[0].abs() && span >= MIN_EDGE_SPAN {
                vert_proj.push(p);
                vert_orig.push(e);
                vert_weights.push(wt);
            }
        }
        if !vert_weights.is_empty() {
            return mean_axis_angle(&vert_proj, &vert_weights)
                >= mean_axis_angle(&vert_orig, &vert_weights);
        }
    }
    true
}

fn moderate_perspective(
    width: usize,
    height: usize,
    matrix: Mat3,
    rot90_k: u8,
    quads: &[Quad],
    labels: &[&str],
) -> Option<Mat3> {
    let (w, h) = (width as f64, height as f64);
    if quads.len() < 2
        || keystone_deg(width, height, matrix[2][0] * w, matrix[2][1] * h) < MIN_PERSPECTIVE_DEG
    {
        return None;
    }
    let kept: Vec<Quad> = quads
        .iter()
        .zip(labels)
        .filter(|(q, lbl)| {
            !EXCLUDED_MODERATION_LABELS.contains(lbl)
                && q.iter().flatten().all(|v| v.is_finite())
        })
        .map(|(&q, _)| q)
        .collect();
    if kept.len() < 2 {
        return None;
    }

    let mut long_indices = Vec::new();
    let mut long_weights = Vec::new();
    let mut long_edges = Vec::new();
    let mut centers = Vec::new();
    for (qi, q) in kept.iter().enumerate() {
        let mut has_long = false;
        for i in 0..4 {
            let j = (i + 1) % 4;
            let dx = q[j][0] - q[i][0];
            let dy = q[j][1] - q[i][1];
            let span = (dx / w).hypot(dy / h);
            if span >= MIN_EDGE_SPAN {
                has_long = true;
                long_indices.push((qi, i));
                long_weights.push(span);
                long_edges.push([dx, dy]);
            }
        }
        if has_long {
            let cx = (q[0][0] + q[1][0] + q[2][0] + q[3][0]) / (4.0 * w);
            let cy = (q[0][1] + q[1][1] + q[2][1] + q[3][1]) / (4.0 * h);
            centers.push([cx, cy]);
        }
    }
    if centers.len() < 2 {
        return None;
    }
    let x_ptp = centers.iter().map(|c| c[0]).fold(f64::NEG_INFINITY, f64::max)
        - centers.iter().map(|c| c[0]).fold(f64::INFINITY, f64::min);
    let y_ptp = centers.iter().map(|c| c[1]).fold(f64::NEG_INFINITY, f64::max)
        - centers.iter().map(|c| c[1]).fold(f64::INFINITY, f64::min);
    if x_ptp.max(y_ptp) < 0.25 {
        return None;
    }

    let projected_angle = |transform: Mat3| -> f64 {
        let mut proj_quads = Vec::with_capacity(kept.len());
        for &q in &kept {
            let Some(pq) = transform_quad_projective(q, transform) else {
                return f64::INFINITY;
            };
            proj_quads.push(pq);
        }
        let edges: Vec<[f64; 2]> = long_indices
            .iter()
            .map(|&(qi, ei)| {
                let q = proj_quads[qi];
                let ej = (ei + 1) % 4;
                [q[ej][0] - q[ei][0], q[ej][1] - q[ei][1]]
            })
            .collect();
        mean_axis_angle(&edges, &long_weights)
    };

    let full = projected_angle(matrix);
    if !full.is_finite() || full < MIN_PERSPECTIVE_DEG {
        return None;
    }
    let upright_roll = 90.0 * ((-(rot90_k as i32)).rem_euclid(4) as f32);
    let upright = build_page_homography(width, height, &[upright_roll, 1.0], 0.3, 0.3, 0.005)
        .unwrap_or_else(eye3);
    let mut half = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            half[r][c] = 0.5 * (upright[r][c] + matrix[r][c]);
        }
    }
    let orig_angle = mean_axis_angle(&long_edges, &long_weights);
    let best = orig_angle.min(full);
    let reduced = projected_angle(half);
    if !(reduced < 0.8 * best && best - reduced > 0.1) {
        return None;
    }
    if reduced >= MIN_PERSPECTIVE_DEG {
        let center = if rot90_k % 2 != 0 {
            [h * 0.5, w * 0.5, 1.0]
        } else {
            [w * 0.5, h * 0.5, 1.0]
        };
        let row2_diff = [half[2][0], half[2][1], half[2][2] - 1.0];
        let mut affine = half;
        for r in 0..3 {
            for c in 0..3 {
                affine[r][c] -= center[r] * row2_diff[c];
            }
        }
        let linear = projected_angle(affine);
        if linear < best && reduced >= 0.8 * linear {
            return Some(affine);
        }
    }
    Some(half)
}

type Frame = (Mat3, (usize, usize), f64);

fn frame_homography(
    width: usize,
    height: usize,
    matrix: Mat3,
    quads: &[Quad],
    labels: &[&str],
    shear_dominant: bool,
) -> Option<Frame> {
    let (w, h) = (width as f64, height as f64);
    let side = w.max(h);
    let corners = transform_quad_projective([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], matrix)?;
    let lower_x = corners.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
    let lower_y = corners.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
    let upper_x = corners.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
    let upper_y = corners.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
    let raw_w = upper_x - lower_x;
    let raw_h = upper_y - lower_y;
    if !raw_w.is_finite()
        || !raw_h.is_finite()
        || raw_w.min(raw_h) < 2.0
        || raw_w.max(raw_h) > 2.5 * side
    {
        return None;
    }
    let mut scale = 1.0;
    if !quads.is_empty() {
        let has_labels = labels.len() == quads.len();
        let mut kept_src = Vec::new();
        let mut kept_dst = Vec::new();
        let mut structural_src = Vec::new();
        let mut structural_dst = Vec::new();
        let mut ratios = Vec::new();
        for (idx, &q) in quads.iter().enumerate() {
            if let Some(wq) = transform_quad_projective(q, matrix) {
                let sa = quad_area(q);
                let da = quad_area(wq);
                if sa > 0.0 && da > 0.0 {
                    kept_src.push(q);
                    kept_dst.push(wq);
                    if has_labels && !EXCLUDED_MODERATION_LABELS.contains(&labels[idx]) {
                        structural_src.push(q);
                        structural_dst.push(wq);
                    }
                    ratios.push((sa / da).sqrt());
                }
            }
        }
        if !kept_src.is_empty() {
            let (check_src, check_dst) = if !structural_src.is_empty() {
                (structural_src.as_slice(), structural_dst.as_slice())
            } else {
                (kept_src.as_slice(), kept_dst.as_slice())
            };
            if would_skew_aligned_layout(check_src, check_dst, width, height, shear_dominant) {
                return None;
            }
            ratios.sort_by(f64::total_cmp);
            let mid = ratios.len() / 2;
            let median = if ratios.len() % 2 == 0 {
                0.5 * (ratios[mid - 1] + ratios[mid])
            } else {
                ratios[mid]
            };
            if median > 1.05 {
                scale = median.min(1.5);
            }
        }
    }
    let max_side = MAX_RECTIFIED_SIDE.min(2400usize.max((side * 1.5).round_ties_even() as usize));
    scale = scale.min(max_side as f64 / raw_w.max(raw_h));
    let out_w = 2usize.max((raw_w * scale).round_ties_even() as usize);
    let out_h = 2usize.max((raw_h * scale).round_ties_even() as usize);
    let frame = [
        [scale, 0.0, -lower_x * scale],
        [0.0, scale, -lower_y * scale],
        [0.0, 0.0, 1.0],
    ];
    Some((mat3_mul(frame, matrix), (out_w, out_h), scale))
}

fn select_projection(
    width: usize,
    height: usize,
    correction: PageCorrection,
    quads: &[Quad],
    labels: &[&str],
) -> (PageCorrection, Option<Frame>) {
    let Some(matrix) = correction.homography else {
        return (correction, None);
    };
    let frame = frame_homography(width, height, matrix, quads, labels, correction.shear_dominant);
    if frame.is_none() || quads.is_empty() || labels.len() != quads.len() {
        return (correction, frame);
    }
    if let Some(candidate) = moderate_perspective(width, height, matrix, correction.rot90_k, quads, labels) {
        if let Some(alt) = frame_homography(width, height, candidate, quads, labels, correction.shear_dominant) {
            return (
                PageCorrection {
                    homography: Some(candidate),
                    ..correction
                },
                Some(alt),
            );
        }
    }
    (correction, frame)
}

/// 纯 Rust 双线性透视采样，越界填充纯白 (255, 255, 255)。
pub fn warp_rgb_bilinear(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    forward_matrix: Mat3,
    dst_w: usize,
    dst_h: usize,
) -> Option<Vec<u8>> {
    if src.len() != src_w.checked_mul(src_h)?.checked_mul(3)? || dst_w == 0 || dst_h == 0 {
        return None;
    }
    let shift_up = [[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]];
    let shift_down = [[1.0, 0.0, -0.5], [0.0, 1.0, -0.5], [0.0, 0.0, 1.0]];
    let sample_matrix = mat3_mul(shift_down, mat3_mul(forward_matrix, shift_up));
    let inv = mat3_inv(sample_matrix)?;
    let mut dst = vec![255u8; dst_w.checked_mul(dst_h)?.checked_mul(3)?];
    let (sw_i, sh_i) = (src_w as isize, src_h as isize);

    for dy in 0..dst_h {
        let fy = dy as f64;
        let row_offset = dy * dst_w * 3;
        for dx in 0..dst_w {
            let fx = dx as f64;
            let denom = inv[2][0] * fx + inv[2][1] * fy + inv[2][2];
            if denom.abs() <= 1e-12 {
                continue;
            }
            let sx = (inv[0][0] * fx + inv[0][1] * fy + inv[0][2]) / denom;
            let sy = (inv[1][0] * fx + inv[1][1] * fy + inv[1][2]) / denom;
            let x0 = sx.floor() as isize;
            let y0 = sy.floor() as isize;
            if x0 < -1 || y0 < -1 || x0 >= sw_i || y0 >= sh_i {
                continue;
            }
            let tx = sx - x0 as f64;
            let ty = sy - y0 as f64;
            let sample = |px: isize, py: isize, c: usize| -> f64 {
                if px < 0 || py < 0 || px >= sw_i || py >= sh_i {
                    255.0
                } else {
                    src[(py as usize * src_w + px as usize) * 3 + c] as f64
                }
            };
            let out_idx = row_offset + dx * 3;
            for c in 0..3 {
                let top = sample(x0, y0, c) * (1.0 - tx) + sample(x0 + 1, y0, c) * tx;
                let bot = sample(x0, y0 + 1, c) * (1.0 - tx) + sample(x0 + 1, y0 + 1, c) * tx;
                let v = (top * (1.0 - ty) + bot * ty).round().clamp(0.0, 255.0);
                dst[out_idx + c] = v as u8;
            }
        }
    }
    Some(dst)
}

pub fn rectify_rgb_image(
    src: &[u8],
    width: usize,
    height: usize,
    correction: PageCorrection,
    quads: &[Quad],
    labels: &[&str],
) -> Option<RectifiedRgb> {
    if width == 0 || height == 0 {
        return None;
    }
    let (correction, frame) = select_projection(width, height, correction, quads, labels);
    let (matrix, (out_w, out_h), scale_ratio) = frame?;
    let rgb = warp_rgb_bilinear(src, width, height, matrix, out_w, out_h)?;
    Some(RectifiedRgb {
        rgb,
        width: out_w,
        height: out_h,
        matrix,
        correction,
        scale_ratio,
    })
}

#[cfg(test)]
mod guard_tests {
    use super::*;

    fn rect_quad(x0: f64, y0: f64, x1: f64, y1: f64) -> Quad {
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    }

    fn tilted_quad(x0: f64, y0: f64, x1: f64, y1: f64, deg: f64) -> Quad {
        let (cx, cy) = (0.5 * (x0 + x1), 0.5 * (y0 + y1));
        let (s, c) = deg.to_radians().sin_cos();
        let mut out = rect_quad(x0, y0, x1, y1);
        for pt in &mut out {
            let (dx, dy) = (pt[0] - cx, pt[1] - cy);
            pt[0] = cx + c * dx - s * dy;
            pt[1] = cy + s * dx + c * dy;
        }
        out
    }

    #[test]
    fn alignment_guard_excludes_slanted_image_boxes_on_straight_page() {
        let corr = plan_page_correction(720, 1000, &[-1.71, 1.0, -2.81, -0.001, 0.016]).unwrap();
        let quads = [
            rect_quad(100.0, 50.0, 620.0, 90.0),
            rect_quad(360.0, 400.0, 520.0, 680.0),
            rect_quad(150.0, 920.0, 580.0, 960.0),
            tilted_quad(60.0, 180.0, 660.0, 880.0, 1.5),
            tilted_quad(100.0, 550.0, 650.0, 890.0, 1.5),
        ];
        let labels = ["header", "text", "footer", "image", "image"];
        let (_, frame) = select_projection(720, 1000, corr, &quads, &labels);
        assert!(frame.is_none());
    }

    #[test]
    fn alignment_guard_keeps_genuinely_tilted_text_page() {
        let corr = plan_page_correction(720, 1000, &[2.2, 1.0, -0.2, 0.001, 0.002]).unwrap();
        let quads = [
            tilted_quad(80.0, 100.0, 620.0, 260.0, -2.2),
            tilted_quad(80.0, 300.0, 620.0, 480.0, -2.2),
            tilted_quad(80.0, 520.0, 620.0, 700.0, -2.2),
        ];
        let labels = ["text", "text", "text"];
        let (_, frame) = select_projection(720, 1000, corr, &quads, &labels);
        assert!(frame.is_some());
    }
}
