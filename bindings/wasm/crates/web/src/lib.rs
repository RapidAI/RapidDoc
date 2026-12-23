use wasm_bindgen::prelude::*;

/// Compile and exercise the same reduction used for native OCR scores.
#[wasm_bindgen]
pub fn pairwise(values: &[f64]) -> f64 {
    rapiddoc_core::ocr::pairwise(values)
}
