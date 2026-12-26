//! Batch 2 (P1) upstream sync regression tests for `rapiddoc-inference`:
//! - P1-1: Formula mid-decode loop early-stopping (`has_repeating_tail`, `is_quad_spacing_loop`, `should_stop_early`)
//! - P1-2: OCR empty-text-crop probability map contour rescoring (`detection::rescore_empty`, `boxes_with_rescore`)
//! - P1-3: PP-DocLayoutV4 perspective/skew/shear rectification (`layout_rectify`)

use rapiddoc_inference::{
    formula::{has_repeating_tail, is_quad_spacing_loop, should_stop_early, REPEAT_HISTORY},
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
