//! Shared seal scheduling. Python supplies model descriptors only.
#[cfg(not(target_arch = "wasm32"))]
use super::*;
#[cfg(target_arch = "wasm32")]
use serde_json::Value;

const RED_EXCESS_THRESHOLD: i16 = 48;

fn det_box(det: &Value) -> Option<[f64; 4]> {
    if let Some(poly) = det.get("poly").and_then(Value::as_array) {
        if poly.len() >= 6 {
            let x0 = poly[0].as_f64()?;
            let y0 = poly[1].as_f64()?;
            let x1 = poly[4].as_f64()?;
            let y1 = poly[5].as_f64()?;
            if x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite() && x1 > x0 && y1 > y0 {
                return Some([x0, y0, x1, y1]);
            }
        }
    }
    None
}

fn overlap_positive(a: [f64; 4], b: [f64; 4]) -> bool {
    a[2].min(b[2]) > a[0].max(b[0]) && a[3].min(b[3]) > a[1].max(b[1])
}

pub(crate) fn is_red_seal_bgr(bgr: &[u8], width: usize, height: usize) -> bool {
    let total = width.saturating_mul(height);
    if total == 0 || bgr.len() < total * 3 {
        return false;
    }
    let mut red_count = 0usize;
    for px in bgr[..total * 3].chunks_exact(3) {
        let excess = px[2] as i16 - px[1].max(px[0]) as i16;
        if excess >= RED_EXCESS_THRESHOLD {
            red_count += 1;
        }
    }
    (red_count as f64) / (total as f64) >= 0.03
}

/// 仅对压表且有明显灰黑底字的红章去灰，保留浅色章、灰度章和无底字的原图。
pub(crate) fn prepare_seal_ocr_bgr(
    bgr: &mut [u8],
    width: usize,
    height: usize,
    seal_box: Option<[f64; 4]>,
    table_boxes: &[[f64; 4]],
) -> bool {
    let Some(seal_box) = seal_box else {
        return false;
    };
    if width < 2 || height < 2 || bgr.len() < width * height * 3 {
        return false;
    }
    if !table_boxes.iter().any(|&t| overlap_positive(seal_box, t)) {
        return false;
    }
    if !is_red_seal_bgr(bgr, width, height) {
        return false;
    }
    let total = width * height;
    let mut dark = vec![false; total];
    for (idx, px) in bgr[..total * 3].chunks_exact(3).enumerate() {
        let hi = px[0].max(px[1]).max(px[2]);
        let lo = px[0].min(px[1]).min(px[2]);
        dark[idx] = hi < 160 && (hi - lo) < 24;
    }
    let mut row_hits = 0usize;
    for y in 0..height {
        let row = &dark[y * width..(y + 1) * width];
        let mut trans = 0usize;
        for x in 1..width {
            if row[x] != row[x - 1] {
                trans += 1;
            }
        }
        if trans >= 6 {
            row_hits += 1;
        }
    }
    if (row_hits as f64) / (height as f64) < 0.04 {
        return false;
    }
    let mut col_hits = 0usize;
    for x in 0..width {
        let mut trans = 0usize;
        for y in 1..height {
            if dark[y * width + x] != dark[(y - 1) * width + x] {
                trans += 1;
            }
        }
        if trans >= 6 {
            col_hits += 1;
        }
    }
    if (col_hits as f64) / (width as f64) < 0.04 {
        return false;
    }
    for px in bgr[..total * 3].chunks_exact_mut(3) {
        let hi = px[0].max(px[1]).max(px[2]);
        px[0] = 255 - (hi - px[0]);
        px[1] = 255 - (hi - px[1]);
        px[2] = 255 - (hi - px[2]);
    }
    true
}

pub(crate) fn collect_red_seals_for_tables(
    dets: &[Value],
    page_rgb: &[u8],
    page_w: usize,
    page_h: usize,
) -> Vec<([f64; 4], [i64; 4])> {
    if page_w == 0 || page_h == 0 || page_rgb.len() < page_w * page_h * 3 {
        return Vec::new();
    }
    let mut pictures = Vec::new();
    let mut seals = Vec::new();
    for d in dets {
        let Some(box_) = det_box(d) else { continue };
        if d.get("original_label").and_then(Value::as_str) == Some("seal") {
            seals.push(box_);
        } else if d.get("category_id").and_then(Value::as_i64) == Some(3) {
            pictures.push(box_);
        }
    }
    if seals.is_empty() {
        return Vec::new();
    }
    let mut red_stamps = Vec::new();
    for stamp in seals {
        let x0 = (stamp[0] as i64).clamp(0, page_w as i64);
        let y0 = (stamp[1] as i64).clamp(0, page_h as i64);
        let x1 = (stamp[2] as i64).clamp(0, page_w as i64);
        let y1 = (stamp[3] as i64).clamp(0, page_h as i64);
        if x1 <= x0 || y1 <= y0 || pictures.iter().any(|&p| overlap_positive(stamp, p)) {
            continue;
        }
        let cw = (x1 - x0) as usize;
        let ch = (y1 - y0) as usize;
        let mut red_count = 0usize;
        for y in 0..ch {
            let row_start = ((y0 as usize + y) * page_w + x0 as usize) * 3;
            for px in page_rgb[row_start..row_start + cw * 3].chunks_exact(3) {
                if px[0] as i16 - px[1].max(px[2]) as i16 >= RED_EXCESS_THRESHOLD {
                    red_count += 1;
                }
            }
        }
        if (red_count as f64) / ((cw * ch) as f64) >= 0.03 {
            red_stamps.push((stamp, [x0, y0, x1, y1]));
        }
    }
    red_stamps
}

/// 在表格识别副本（RGB 像素）上局部淡去浅红印色，不修改原页图像。
pub(crate) fn apply_table_seal_mask_rgb(
    table_rgb: &mut [u8],
    tw: usize,
    th: usize,
    crop_origin: [i64; 2],
    crop_end: [i64; 2],
    table_box: [f64; 4],
    red_stamps: &[([f64; 4], [i64; 4])],
) -> bool {
    if red_stamps.is_empty() || tw == 0 || th == 0 || table_rgb.len() < tw * th * 3 {
        return false;
    }
    let regions: Vec<[i64; 4]> = red_stamps
        .iter()
        .filter(|(stamp, _)| overlap_positive(*stamp, table_box))
        .map(|(_, bounds)| *bounds)
        .collect();
    if regions.is_empty() {
        return false;
    }
    let total = tw * th;
    let mut other_red = vec![false; total];
    let mut inside = vec![false; total];
    for (idx, px) in table_rgb[..total * 3].chunks_exact(3).enumerate() {
        let excess = px[0] as i16 - px[1].max(px[2]) as i16;
        if excess >= RED_EXCESS_THRESHOLD {
            other_red[idx] = true;
        }
    }
    let (x0, y0, x1, y1) = (crop_origin[0], crop_origin[1], crop_end[0], crop_end[1]);
    for [sx, sy, ex, ey] in regions {
        let left = (sx - x0).clamp(0, tw as i64) as usize;
        let top = (sy - y0).clamp(0, th as i64) as usize;
        let right = (ex.min(x1) - x0).clamp(0, tw as i64) as usize;
        let bottom = (ey.min(y1) - y0).clamp(0, th as i64) as usize;
        if right <= left || bottom <= top {
            continue;
        }
        for y in top..bottom {
            let row = y * tw;
            for x in left..right {
                inside[row + x] = true;
            }
        }
        let pad = ((right - left).max(bottom - top) as f64 * 0.05).round_ties_even() as usize;
        let py0 = top.saturating_sub(pad);
        let py1 = (bottom + pad).min(th);
        let px0 = left.saturating_sub(pad);
        let px1 = (right + pad).min(tw);
        for y in py0..py1 {
            let row = y * tw;
            for x in px0..px1 {
                other_red[row + x] = false;
            }
        }
    }
    if other_red.into_iter().any(|b| b) {
        return false;
    }
    let mut changed = false;
    for (idx, px) in table_rgb[..total * 3].chunks_exact_mut(3).enumerate() {
        if !inside[idx] {
            continue;
        }
        let r = px[0];
        let g = px[1];
        let b = px[2];
        let excess = r as i16 - g.max(b) as i16;
        if excess > 0 && r >= 224 && g.min(b) >= 96 {
            px[0] = 255;
            px[1] = 255;
            px[2] = 255;
            changed = true;
        }
    }
    changed
}

#[cfg(not(target_arch = "wasm32"))]
impl Engine {
    pub(super) fn seals(
        &mut self,
        page: &mut Page,
        r: &Request,
        resolve: &mut Resolver<'_>,
        progress: &mut dyn FnMut(Progress<'_>) -> Result<(), Error>,
        timings: &mut Timings,
    ) -> Result<(), Error> {
        let elapsed = std::time::Instant::now();
        let loading = self.models.initialization_time();
        let indices = array(&page.plan["model"]["layout_dets"])?
            .iter()
            .enumerate()
            .filter_map(|(i, d)| (Region::detection(d) == Some(Region::Seal)).then_some(i))
            .collect::<Vec<_>>();
        if indices.is_empty() {
            return Ok(());
        }
        let path = r
            .geos_library
            .as_deref()
            .ok_or_else(|| error("Seal recognition requires the GEOS runtime"))?;
        let cropper = rapiddoc_inference::seal::Cropper::load(path)?;
        let pixels = crate::legacy_page::assets::Pixels::decode(&page.image.png)?;
        if pixels.channels != 3 {
            return Err(error("Seal page must be RGB"));
        }
        let table_boxes: Vec<[f64; 4]> = array(&page.plan["model"]["layout_dets"])?
            .iter()
            .filter(|d| Region::detection(d) == Some(Region::Table))
            .filter_map(det_box)
            .collect();
        for (done, index) in indices.iter().copied().enumerate() {
            progress(Progress {
                completed: Some(done),
                elapsed_seconds: Some(
                    elapsed
                        .elapsed()
                        .saturating_sub(self.models.initialization_time() - loading)
                        .as_secs_f64(),
                ),
                total: Some(indices.len()),
                stage: "seal",
                page_index: Some(page.index),
                detail: Some(format!("regions {}/{}", done + 1, indices.len())),
            })?;
            let det = &page.plan["model"]["layout_dets"][index];
            let poly = array(&det["poly"])?;
            let mut bounds = [0i64; 4];
            for (to, i) in bounds.iter_mut().zip([0, 1, 4, 5]) {
                *to = poly
                    .get(i)
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| error("Invalid seal layout bounds"))?
                    .trunc() as i64;
            }
            let polygon = if let Some(points) = det.get("polygon_points").filter(|p| !p.is_null()) {
                <Vec<[f64; 2]>>::deserialize(points)
                    .map_err(|e| error(&e.to_string()))?
            } else {
                vec![]
            };
            let started = std::time::Instant::now();
            let mut region = rapiddoc_inference::seal::layout_crop(
                &pixels.data,
                pixels.width,
                pixels.height,
                bounds,
                &polygon,
            )?;
            if !table_boxes.is_empty() {
                prepare_seal_ocr_bgr(
                    &mut region.bgr,
                    region.width,
                    region.height,
                    det_box(det),
                    &table_boxes,
                );
            }
            timings.add("seal_region_crop", started, 1);
            let started = std::time::Instant::now();
            let boxes = self.models.with_lazy("seal_detector", resolve, |model| {
                model.detect_seal_bgr(&region.bgr, region.width, region.height)
            })?;
            timings.add("seal_detection", started, 1);
            if boxes.is_empty() {
                continue;
            }
            let started = std::time::Instant::now();
            let images = boxes
                .iter()
                .map(|b| {
                    cropper
                        .crop(&region.bgr, region.width, region.height, &b.points)
                        .map(|c| rapiddoc_inference::recognition_batch::Image {
                            bgr: c.bgr,
                            width: c.width,
                            height: c.height,
                        })
                })
                .collect::<Result<Vec<_>, _>>()?;
            timings.add("seal_rectification", started, images.len());
            let started = std::time::Instant::now();
            let recognized = self.models.with_lazy("seal_recognizer", resolve, |model| {
                model.recognize_images(&images, 6)
            })?;
            timings.add("seal_recognition", started, recognized.len());
            // Original RapidOcrModel drops scores <0.5; no surviving entries means
            // _run_seal_ocr leaves any pre-existing layout text untouched.
            let accepted = recognized
                .into_iter()
                .filter(|r| crate::region_flow::seal_line(r.confidence.into()))
                .collect::<Vec<_>>();
            if !accepted.is_empty() {
                page.plan["model"]["layout_dets"][index]["text"] = json!(accepted
                    .into_iter()
                    .filter_map(|r| (!r.text.is_empty()).then_some(r.text))
                    .collect::<Vec<_>>());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod seal_table_tests {
    use super::*;

    #[test]
    fn seal_ocr_preprocessing_and_table_mask_match_policy() {
        let mut bgr = vec![255u8; 60 * 60 * 3];
        for y in 5..25 {
            for x in 5..55 {
                let i = (y * 60 + x) * 3;
                bgr[i] = 40;
                bgr[i + 1] = 40;
                bgr[i + 2] = 230;
            }
        }
        for y in (28..56).step_by(2) {
            for x in (6..54).step_by(4) {
                for dx in 0..2 {
                    let i = (y * 60 + x + dx) * 3;
                    bgr[i] = 50;
                    bgr[i + 1] = 50;
                    bgr[i + 2] = 50;
                }
            }
        }
        assert!(is_red_seal_bgr(&bgr, 60, 60));
        let mut untouched = bgr.clone();
        assert!(!prepare_seal_ocr_bgr(
            &mut untouched,
            60,
            60,
            Some([10.0, 10.0, 70.0, 70.0]),
            &[[200.0, 200.0, 300.0, 300.0]]
        ));
        assert!(prepare_seal_ocr_bgr(
            &mut bgr,
            60,
            60,
            Some([10.0, 10.0, 70.0, 70.0]),
            &[[0.0, 0.0, 100.0, 100.0]]
        ));
        let dark_px = (28 * 60 + 6) * 3;
        assert_eq!(&bgr[dark_px..dark_px + 3], &[255, 255, 255]);

        let mut page_rgb = vec![255u8; 120 * 120 * 3];
        for y in 45..75 {
            for x in 45..75 {
                let i = (y * 120 + x) * 3;
                page_rgb[i] = 240;
                page_rgb[i + 1] = 140;
                page_rgb[i + 2] = 140;
            }
        }
        let blk = (60 * 120 + 60) * 3;
        page_rgb[blk..blk + 3].copy_from_slice(&[20, 20, 20]);
        let dets = vec![
            json!({"category_id": 5, "original_label": "table", "poly": [10,10,110,10,110,110,10,110]}),
            json!({"category_id": 3, "original_label": "seal", "poly": [40,40,80,40,80,80,40,80]}),
        ];
        let stamps = collect_red_seals_for_tables(&dets, &page_rgb, 120, 120);
        assert_eq!(stamps.len(), 1);
        let mut crop = vec![255u8; 100 * 100 * 3];
        for y in 0..100 {
            let src = ((10 + y) * 120 + 10) * 3;
            let dst = y * 100 * 3;
            crop[dst..dst + 300].copy_from_slice(&page_rgb[src..src + 300]);
        }
        assert!(apply_table_seal_mask_rgb(
            &mut crop,
            100,
            100,
            [10, 10],
            [110, 110],
            [10.0, 10.0, 110.0, 110.0],
            &stamps
        ));
        let stamp_px = (40 * 100 + 40) * 3;
        let text_px = (50 * 100 + 50) * 3;
        assert_eq!(&crop[stamp_px..stamp_px + 3], &[255, 255, 255]);
        assert_eq!(&crop[text_px..text_px + 3], &[20, 20, 20]);
    }
}
