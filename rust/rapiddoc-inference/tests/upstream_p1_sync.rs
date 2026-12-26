//! Batch 2 (P1) upstream sync regression tests for `rapiddoc-inference`:
//! - P1-1: Formula mid-decode loop early-stopping (`has_repeating_tail`, `is_quad_spacing_loop`, `should_stop_early`)
//! - P1-2: OCR empty-text-crop probability map contour rescoring (`detection::rescore_empty`, `boxes_with_rescore`)
//! - P1-3: PP-DocLayoutV4 perspective/skew/shear rectification (`layout_rectify`)

use rapiddoc_inference::{
    detection::{self, Config},
    formula::{has_repeating_tail, is_quad_spacing_loop, should_stop_early, REPEAT_HISTORY},
    layout_rectify::{
        build_page_homography, keystone_deg, mat3_inv, plan_page_correction, rectify_rgb_image,
        split_roll, transform_point_projective, transform_quad_projective, Quad,
    },
};

#[test]
fn p1_1_quad_spacing_loop_detection() {
    let mut seq = Vec::with_capacity(256);
    for _ in 0..128 {
        seq.push(82);
        seq.push(2189);
    }
    assert!(is_quad_spacing_loop(&seq));

    let mut swapped = Vec::with_capacity(256);
    for _ in 0..128 {
        swapped.push(2189);
        swapped.push(82);
    }
    assert!(is_quad_spacing_loop(&swapped));

    swapped[10] = 999;
    assert!(!is_quad_spacing_loop(&swapped));
    assert!(!is_quad_spacing_loop(&seq[..254]));
}

#[test]
fn p1_1_has_repeating_tail_variants_and_protections() {
    // 1. Unclosed \begin{ accumulation (>= 16 unclosed begins).
    let mut unclosed = Vec::with_capacity(768);
    // Prefix with diverse vocab including 82, 2601, 113, 10..40 so current <= previous.
    for i in 0..512 {
        let tok = match i % 16 {
            0 => 82,
            1 => 2601,
            2 => 113,
            k => 100 + k as i64,
        };
        unclosed.push(tok);
    }
    for i in 0..256 {
        let tok = match i % 16 {
            0 => 82,
            1 => 2601,
            2 => 113,
            k => 100 + k as i64,
        };
        unclosed.push(tok);
    }
    assert!(has_repeating_tail(&unclosed));

    // 2. Vocab collapse + repeated 8-gram (>= 16 occurrences in 256 tail).
    let mut collapse = Vec::with_capacity(768);
    for i in 0..512 {
        collapse.push(100 + (i % 64) as i64);
    }
    let phrase: [i64; 8] = [100, 101, 102, 103, 104, 105, 106, 107];
    for i in 0..256 {
        collapse.push(phrase[i % 8]);
    }
    assert!(has_repeating_tail(&collapse));

    // 3. Long period (period = 48) repeating over >= 512 after a different prefix.
    let mut long_period = Vec::with_capacity(REPEAT_HISTORY);
    for i in 0..256 {
        long_period.push(200 + (i % 48) as i64);
    }
    // Perturb early prefix so full history is not globally periodic.
    long_period[0] = 205;
    long_period[1] = 204;
    for i in 0..768 {
        long_period.push(200 + (i % 48) as i64);
    }
    assert!(has_repeating_tail(&long_period));

    // 4. Matrix/alignment protection: '&' (28) present in last 128 without >=2 '=' and >=2 env pairs.
    let mut matrix = Vec::with_capacity(768);
    for i in 0..768 {
        let tok = match i % 8 {
            0 => 28,
            k => 300 + k as i64,
        };
        matrix.push(tok);
    }
    assert!(!has_repeating_tail(&matrix));

    // 5. Valid derivation introducing new token in tail -> must NOT stop.
    let mut valid = Vec::with_capacity(768);
    for i in 0..512 {
        valid.push(400 + (i % 40) as i64);
    }
    for i in 0..255 {
        valid.push(400 + (i % 8) as i64);
    }
    valid.push(9999);
    assert!(!has_repeating_tail(&valid));
}

#[test]
fn p1_1_should_stop_early_at_checkpoint_via_compact_table() {
    // Compact vocab: id 0 -> 0 (BOS), id 1 -> 82 ('\\'), id 2 -> 2 (EOS), id 3 -> 2189 ('quad'), id 4.. -> normal
    let mut table = vec![0i64; 100];
    table[1] = 82;
    table[2] = 2;
    table[3] = 2189;
    for i in 4..100 {
        table[i] = 500 + i as i64;
    }

    // Build history crossing checkpoint 768 (pos = 768, len = 769) with alternating \quad in tail
    // but broken short-period guard? Wait: short-period guard catches period 2 over 96 tokens first,
    // so test long-period 48 at checkpoint 1024 where short-period (1..16) does NOT trigger and it % 6 != 0!
    let mut hist = vec![0usize]; // BOS at index 0
    for i in 0..256 {
        hist.push(10 + (i % 48));
    }
    hist[1] = 15;
    hist[2] = 14;
    for i in 0..768 {
        hist.push(10 + (i % 48));
    }
    assert_eq!(hist.len(), 1025); // pos = 1024
    // prev_len = 1021 (prev_pos = 1020 -> 1020/256 = 3, 1024/256 = 4), it = 1 (not multiple of 6).
    assert!(should_stop_early(&table, &hist, 1021, 1));
    // Same history when NOT crossing a 256 boundary should not trigger checkpoint check.
    assert!(!should_stop_early(&table, &hist, 1025, 1));
}

#[test]
fn p1_2_ocr_empty_crop_contour_rescoring_recovers_curved_line() {
    // Construct a 128x128 probability map with an L-shaped contour.
    // Its minimum rotated rectangle (minAreaRect) is mostly background zeros (fast score ~0.25 < 0.6),
    // whereas exact contour scoring measures only the L-shaped stroke interior (slow score ~0.88 > 0.6).
    let (w, h) = (128usize, 128usize);
    let mut prob = vec![0.0f32; w * h];
    for y in 24..32 {
        for x in 24..104 {
            prob[y * w + x] = 0.88;
        }
    }
    for y in 24..104 {
        for x in 24..32 {
            prob[y * w + x] = 0.88;
        }
    }
    let cfg = Config::body(); // threshold=0.3, box_threshold=0.6, unclip_ratio=1.5

    // Standard fast path misses the contour because minAreaRect mean < 0.6.
    let fast_boxes = detection::boxes(&prob, w, h, w, h, &cfg).unwrap();
    assert!(
        fast_boxes.is_empty(),
        "expected fast minAreaRect scoring to miss L-shaped contour, got {:?}",
        fast_boxes
    );

    // Rescoring the exact same probability map via slow contour scoring recovers it!
    let rescored = detection::rescore_empty(&prob, w, h, w, h, &cfg).unwrap();
    assert_eq!(rescored.len(), 1);

    let (with_rescore, recovered) =
        detection::boxes_with_rescore(&prob, w, h, w, h, &cfg, true).unwrap();
    assert!(recovered);
    assert_eq!(with_rescore.len(), 1);

    // Disabled rescore preserves zero detections.
    let (without_rescore, recovered_false) =
        detection::boxes_with_rescore(&prob, w, h, w, h, &cfg, false).unwrap();
    assert!(!recovered_false);
    assert!(without_rescore.is_empty());
}

fn rotated_quad(cx: f64, cy: f64, w: f64, h: f64, deg: f64) -> Quad {
    let rad = deg.to_radians();
    let (c, s) = (rad.cos(), rad.sin());
    let corners = [
        (-w * 0.5, -h * 0.5),
        (w * 0.5, -h * 0.5),
        (w * 0.5, h * 0.5),
        (-w * 0.5, h * 0.5),
    ];
    corners.map(|(dx, dy)| [cx + dx * c - dy * s, cy + dx * s + dy * c])
}

#[test]
fn p1_3_rectify_plan_aligned_veto_and_skew_roundtrip() {
    assert_eq!(split_roll(92.5), (1, 2.5));
    assert_eq!(split_roll(-88.0), (3, 2.0));
    assert!(keystone_deg(1000, 1000, 0.2, 0.0) > 5.0);

    // 1. Aligned horizontal layout blocks should veto spurious small roll prediction during rectification.
    let aligned_quads = vec![
        rotated_quad(200.0, 100.0, 240.0, 50.0, 0.0),
        rotated_quad(200.0, 250.0, 240.0, 50.0, 0.0),
        rotated_quad(200.0, 400.0, 240.0, 50.0, 0.0),
    ];
    let aligned_labels = vec!["text", "text", "text"];
    let rgb = vec![240u8; 400 * 500 * 3];

    let plan_skew = plan_page_correction(400, 500, &[6.0, 0.96, 0.0, 0.0, 0.0])
        .expect("skew above threshold should produce a plan");
    assert!(plan_skew.homography.is_some());
    assert_eq!(plan_skew.rot90_k, 0);
    // Aligned horizontal layout vetoes the homography inside rectify_rgb_image.
    assert!(rectify_rgb_image(&rgb, 400, 500, plan_skew, &aligned_quads, &aligned_labels).is_none());

    // Aligned layout with 95° roll: plan provides rot90_k = 3 fallback when rectify_rgb_image vetoes homography.
    let plan_quarter = plan_page_correction(400, 500, &[95.0, 0.96, 0.0, 0.0, 0.0])
        .expect("95 deg roll should produce a plan with rot90 fallback");
    assert_eq!(plan_quarter.rot90_k, 3);
    assert!(rectify_rgb_image(&rgb, 400, 500, plan_quarter, &aligned_quads, &aligned_labels).is_none());

    // 2. Truly skewed page: quads rotated by -8° so +8° roll rectifies them.
    let scaled_quads = vec![
        rotated_quad(200.0, 125.0, 220.0, 50.0, -8.0),
        rotated_quad(200.0, 250.0, 220.0, 50.0, -8.0),
        rotated_quad(200.0, 375.0, 220.0, 50.0, -8.0),
    ];
    let plan_real = plan_page_correction(400, 500, &[8.0, 0.97, 0.0, 0.0, 0.0])
        .expect("8 deg roll should produce a plan");
    let rectified = rectify_rgb_image(&rgb, 400, 500, plan_real, &scaled_quads, &aligned_labels)
        .expect("expected skew rectification to succeed");
    assert_eq!(rectified.rgb.len(), rectified.width * rectified.height * 3);
    assert!(rectified.scale_ratio > 0.0);

    // Forward + inverse homography round-trip on an interior quad.
    let sample_quad = scaled_quads[1];
    let projected = transform_quad_projective(sample_quad, rectified.matrix)
        .expect("quad projection must succeed");
    let inv = mat3_inv(rectified.matrix).expect("matrix must be invertible");
    for (orig, proj) in sample_quad.iter().zip(projected.iter()) {
        let restored = transform_point_projective(*proj, inv).expect("inverse projection");
        assert!(
            (restored[0] - orig[0]).abs() < 1e-4 && (restored[1] - orig[1]).abs() < 1e-4,
            "roundtrip mismatch: orig={orig:?} restored={restored:?}"
        );
    }

    // 3. Low confidence is always skipped.
    assert!(build_page_homography(400, 500, &[0.0, 0.99, 0.0, 0.0, 0.0], 0.3, 0.3, 0.005).is_none());
    assert!(plan_page_correction(400, 500, &[10.0, 0.5, 0.0, 0.0, 0.0]).is_none());
}
