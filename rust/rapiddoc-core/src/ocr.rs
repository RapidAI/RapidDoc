//! OCR 文字与四角契约；坐标单位由包含它的输出类型声明。
use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
pub struct TextLine {
    pub points: [[f64; 2]; 4],
    pub text: String,
    pub confidence: f64,
    pub detection_score: f64,
}

/// NumPy-compatible FP64 reduction for OCR confidence and text geometry.
/// Keep the grouping stable near decision thresholds. See licenses/NUMPY-PAIRWISE.txt.
pub fn pairwise(values: &[f64]) -> f64 {
    if values.len() < 8 {
        return values.iter().fold(-0., |a, b| a + b);
    }
    if values.len() > 128 {
        let middle = (values.len() / 2) / 8 * 8;
        return pairwise(&values[..middle]) + pairwise(&values[middle..]);
    }
    let mut sums: [f64; 8] = values[..8].try_into().unwrap();
    let full = values.len() / 8 * 8;
    for chunk in values[8..full].as_chunks::<8>().0 {
        for i in 0..8 {
            sums[i] += chunk[i];
        }
    }
    let sum =
        ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]));
    values[full..].iter().fold(sum, |a, b| a + b)
}

/// Very pale bleed-through filter for unowned full-page recovery candidates.
pub fn has_foreground_ink(bgr: &[u8]) -> bool {
    let count = bgr.len() / 3;
    if count == 0 { return false; }
    let mut histogram = [0usize; 256];
    for pixel in bgr.chunks_exact(3) {
        histogram[(pixel[0] as usize + pixel[1] as usize + pixel[2] as usize) / 3] += 1;
    }
    let target = ((count - 1) as f64 * 0.9).ceil() as usize;
    let mut cumulative = 0;
    let background = histogram.iter().position(|n| {
        cumulative += n;
        cumulative > target
    }).unwrap_or(255);
    background < 200 || histogram[..=180.min(background.saturating_sub(60))].iter().sum::<usize>() * 100 >= count
}
