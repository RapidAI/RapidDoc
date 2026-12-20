#![allow(dead_code)]
#[path = "../../../../../rust/rapiddoc-inference/src/ocr/preprocess.rs"]
mod preprocess;
#[path = "../../../../../rust/rapiddoc-inference/src/ocr/detection_preprocess.rs"]
mod detection_preprocess;
#[path = "../../../../../rust/rapiddoc-inference/src/ocr/detection.rs"]
mod detection;
#[path = "../../../../../rust/rapiddoc-inference/src/ocr/detection_geometry.rs"]
mod detection_geometry;
#[path = "../../../../../rust/rapiddoc-inference/src/ocr/detection_offset.rs"]
mod detection_offset;
#[path = "../../../../../rust/rapiddoc-inference/src/ocr/detection_mask.rs"]
mod detection_mask;
#[path = "../../../../../rust/rapiddoc-inference/src/ocr/ctc.rs"]
mod ctc;
#[path = "../../../../../rust/rapiddoc-inference/src/ocr/recognition_batch.rs"]
mod recognition_batch;
#[path = "../../../../../rust/rapiddoc-inference/src/ocr/numpy_argsort.rs"]
mod numpy_argsort;
#[path = "../../../../../rust/rapiddoc-inference/src/image/crop.rs"]
mod crop;
#[path = "../../../../../rust/rapiddoc-inference/src/layout/contour.rs"]
mod layout_contour;
#[path = "../../../../../rust/rapiddoc-inference/src/image/orientation.rs"]
mod orientation;
#[path = "../../../../../rust/rapiddoc-inference/src/table/structure.rs"]
mod table_structure;
#[path = "../../../../../rust/rapiddoc-inference/src/formula/preprocess.rs"]
mod formula_preprocess;
#[path = "../../../../../rust/rapiddoc-inference/src/ocr/unicode_fix.rs"]
mod unicode_fix;
#[path = "../../../../../rust/rapiddoc-inference/src/image/pillow_resize.rs"]
mod pillow_resize;
use rapiddoc_core::{Error, ErrorCode};
use serde_json::{json, Value};
use std::cell::RefCell;
include!(concat!(env!("OUT_DIR"), "/adapted.rs"));
fn error(code: ErrorCode, v: impl std::fmt::Display) -> Error {
    Error {
        code,
        message: v.to_string(),
    }
}
#[derive(serde::Serialize)]
struct Orientation {
    rotation_degrees: u16,
    score: f32,
    margin: f32,
}
#[derive(Default)]
struct TensorOutput {
    shape: Vec<i64>,
    values: Vec<f32>,
}
fn main() {
    std::env::set_var("TOKENIZERS_PARALLELISM", "false")
}
#[derive(Default)]
struct Page {
    png: Vec<u8>,
    keys: Vec<u8>,
    width: usize,
    height: usize,
    input: Vec<f32>,
    first: Vec<f32>,
    second: Vec<f32>,
    ids: Vec<i64>,
    json: Vec<u8>,
}
thread_local! {static PAGE:RefCell<Page>=RefCell::default();}
fn buffer<T: Default + Clone>(v: &mut Vec<T>, n: usize) -> usize {
    v.resize(n, T::default());
    v.as_mut_ptr() as usize
}
#[no_mangle]
pub extern "C" fn reserve(kind: u32, n: usize) -> usize {
    if n > 32_000_000 {
        return 0;
    }
    PAGE.with_borrow_mut(|p| match kind {
        0 => buffer(&mut p.png, n),
        1 => buffer(&mut p.keys, n),
        2 => buffer(&mut p.first, n),
        3 => buffer(&mut p.second, n),
        4 => buffer(&mut p.ids, n),
        _ => 0,
    })
}
fn reply(f: impl FnOnce(&mut Page) -> Result<Value, Error>) -> usize {
    PAGE.with_borrow_mut(|p| {
        let value = f(p).unwrap_or_else(|e| json!({"error":e.message}));
        p.json = serde_json::to_vec(&value).unwrap();
        p.json.as_ptr() as usize
    })
}
#[no_mangle]
pub extern "C" fn prepare(kind: u32) -> usize {
    reply(|p| {
        let (shape, values) = if kind == 3 {
            let v = formula_preprocess::from_png(&p.png, 384, 384)?;
            (v.shape, v.values)
        } else {
            let (mut bgr, w, h) = if kind == 2 {
                preprocess::decode_pipeline_rgb(&p.png, 16_000_000)?
            } else {
                preprocess::decode_png(&p.png, 16_000_000)?
            };
            p.width = w;
            p.height = h;
            let t = match kind {
                0 => {
                    for px in bgr.chunks_exact_mut(3) {
                        px.swap(0, 2)
                    }
                    orientation::prepare_rgb(&bgr, w, h, 16_000_000, 32_000_000)?
                }
                1 => table_structure::prepare(&bgr, w, h, 32_000_000)?.tensor,
                _ => seal::prepare(&bgr, w, h)?,
            };
            (t.shape, t.values)
        };
        p.input = values;
        Ok(json!({"shape":shape,"address":p.input.as_ptr() as usize,"size":p.input.len()}))
    })
}
#[no_mangle]
pub extern "C" fn decode(kind: u32, a: usize, b: usize) -> usize {
    reply(|p| {
        let dict = std::str::from_utf8(&p.keys).map_err(|e| error(ErrorCode::InvalidInput, e))?;
        let tensor = |shape, values| TensorOutput { shape, values };
        let first = std::mem::take(&mut p.first);
        let (w, h) = (p.width, p.height);
        Ok(match kind {
            0 => json!(orientation_output(dict, tensor(vec![1, 4], first))?),
            1 => json!(table_structure::decode(
                &tensor(vec![1, a as i64, 8], first),
                &tensor(vec![1, a as i64, b as i64], std::mem::take(&mut p.second)),
                &table_structure::alphabet(dict)?,
                w,
                h,
                table_structure::Variant::SlanetPlus
            )?),
            2 => json!(seal::polygons(&first, a, b, w, h)?),
            _ => {
                let ids = p
                    .ids
                    .iter()
                    .map(|&id| u32::try_from(id).map_err(|e| error(ErrorCode::InvalidInput, e)))
                    .collect::<Result<Vec<_>, _>>()?;
                json!(formula::Decoder::new(dict)?.decode(&[ids])?)
            }
        })
    })
}
#[no_mangle]
pub extern "C" fn length() -> usize {
    PAGE.with_borrow(|p| p.json.len())
}
#[no_mangle]
pub extern "C" fn release() {
    PAGE.with_borrow_mut(|p| *p = Page::default())
}
