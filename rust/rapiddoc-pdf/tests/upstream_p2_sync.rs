//! Batch 3 (P2) upstream sync regression tests for `rapiddoc-pdf`:
//! - P2-1: 64 KiB JPEG header fallback (`has_jpeg_header`)
//! - P2-2: Oversized baseline JPEG IDCT scaling decode (`is_baseline_jpeg`, `jpeg_draft_divisor`, `decode_jpeg_rgb_within_budget`)
//! - P2-3: Wide foldout horizontal pagination (`find_wide_folds`)

use rapiddoc_pdf::pagination::{
    decode_jpeg_rgb_within_budget, find_wide_folds, has_jpeg_header, is_baseline_jpeg,
    jpeg_draft_divisor,
};

fn encode_baseline_jpeg(width: usize, height: usize) -> Vec<u8> {
    let mut pixels = vec![0u8; width * height * 3];
    for chunk in pixels.chunks_exact_mut(3) {
        chunk.copy_from_slice(&[240, 235, 230]);
    }
    let mut comp = turbojpeg::Compressor::new().unwrap();
    comp.set_quality(85).unwrap();
    comp.compress_to_vec(turbojpeg::Image {
        pixels: pixels.as_slice(),
        width,
        height,
        pitch: width * 3,
        format: turbojpeg::PixelFormat::RGB,
    })
    .unwrap()
}

fn make_wide_foldout_rgb(
    width: usize,
    height: usize,
    fold_xs: &[usize],
    cross_fold_line: bool,
    two_row_gap: bool,
) -> Vec<u8> {
    let mut rgb = vec![245u8; width * height * 3];
    for &fx in fold_xs {
        for y in 0..height {
            for dx in 0..2 {
                let idx = (y * width + fx + dx) * 3;
                rgb[idx] = 60;
                rgb[idx + 1] = 60;
                rgb[idx + 2] = 60;
            }
        }
    }
    let mut bounds = Vec::with_capacity(fold_xs.len() + 2);
    bounds.push(0);
    bounds.extend_from_slice(fold_xs);
    bounds.push(width);
    for w in bounds.windows(2) {
        let (start, end) = (w[0], w[1]);
        let mut y = 40;
        let mut line_idx = 0usize;
        while y < height - 40 {
            if !(two_row_gap && (220..=380).contains(&y)) {
                let shift = (line_idx * 5) % 13;
                let mut x = start + 50 + shift;
                while x + 5 < end - 50 {
                    for dy in 0..8 {
                        for dx in 0..5 {
                            let idx = ((y + dy) * width + x + dx) * 3;
                            rgb[idx] = 35;
                            rgb[idx + 1] = 35;
                            rgb[idx + 2] = 35;
                        }
                    }
                    x += 17;
                }
            }
            y += 18;
            line_idx += 1;
        }
    }
    if cross_fold_line {
        let mid = height / 2;
        for dy in 0..4 {
            for x in 20..(width - 20) {
                let idx = ((mid + dy) * width + x) * 3;
                rgb[idx] = 20;
                rgb[idx + 1] = 20;
                rgb[idx + 2] = 20;
            }
        }
    }
    rgb
}

#[test]
fn p2_1_and_2_jpeg_header_fallback_and_draft_budget_decode() {
    let jpg = encode_baseline_jpeg(800, 600);
    assert!(has_jpeg_header(&jpg));
    assert!(is_baseline_jpeg(&jpg));

    assert!(!has_jpeg_header(b"\xff\xd8\xff\x00not_a_jpeg"));
    assert!(!is_baseline_jpeg(b"\x89PNG\r\n\x1a\n"));

    // 800x600 = 480k px > 200k budget -> chooses 1/2 IDCT scaling.
    let (divisor, orig) = jpeg_draft_divisor(&jpg, 200_000, 1_000_000).unwrap();
    assert_eq!(divisor, 2);
    assert_eq!(orig, Some((800, 600)));

    let (decoded, orig_size, used_divisor) =
        decode_jpeg_rgb_within_budget(&jpg, 200_000, 1_000_000)
            .unwrap()
            .expect("draft decode should succeed");
    assert_eq!(used_divisor, 2);
    assert_eq!(orig_size, (800, 600));
    assert!((decoded.width() as usize) * (decoded.height() as usize) <= 200_000);

    // Exceeding max_source_pixels returns ResourceLimit error.
    assert!(jpeg_draft_divisor(&jpg, 200_000, 300_000).is_err());
}

#[test]
fn p2_3_wide_foldouts_detect_and_reject_ambiguous() {
    let valid = make_wide_foldout_rgb(1500, 600, &[500, 1000], false, false);
    let cuts = find_wide_folds(&valid, 1500, 600, 128).expect("valid 3-panel foldout");
    assert_eq!(cuts.len(), 4);
    assert_eq!(cuts[0], 0);
    assert_eq!(cuts[3], 1500);
    assert!((cuts[1] as isize - 500).abs() <= 2);
    assert!((cuts[2] as isize - 1000).abs() <= 2);

    // Horizontal line crossing fold margin -> rejected.
    let crossed = make_wide_foldout_rgb(1500, 600, &[500, 1000], true, false);
    assert!(find_wide_folds(&crossed, 1500, 600, 128).is_none());

    // Two-row stacked layout with wide horizontal gap -> rejected.
    let two_row = make_wide_foldout_rgb(1500, 600, &[500, 1000], false, true);
    assert!(find_wide_folds(&two_row, 1500, 600, 128).is_none());
}
