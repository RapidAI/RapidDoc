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
mod seal;
fn main() {}
use rapiddoc_core::{Error, ErrorCode};
use serde_json::{Value, json};
use std::cell::RefCell;
use recognition_batch::{Image, Batch};

const MAX: usize = 32_000_000;
fn invalid(message: impl ToString) -> Error {
    Error {
        code: ErrorCode::InvalidInput,
        message: message.to_string(),
    }
}
#[derive(Default)]
struct Page {
    bgr: Vec<u8>,
    w: usize,
    h: usize,
    boxes: Vec<detection::Detection>,
    crops: Vec<Image>,
    batches: std::collections::VecDeque<Batch>,
    lines: Vec<Option<ctc::Recognition>>,
    tensor: Vec<f32>,
    input: Vec<u8>,
    output: Vec<u8>,
}
#[derive(Default)]
struct Runtime {
    page: Page,
    alphabet: Vec<String>,
}
thread_local! {static STATE:RefCell<Runtime>=RefCell::default();}

impl Page {
    fn prepare(&mut self) -> Result<Value, Error> {
        let config = detection_preprocess::DetectionConfig::default();
        let bytes = std::mem::take(&mut self.input);
        (self.bgr, self.w, self.h) = if bytes.starts_with(&[0xff, 0xd8]) {
            let header = turbojpeg::read_header(&bytes).map_err(invalid)?;
            preprocess::check_size(header.width, header.height, config.max_pixels)?;
            let decoded =
                turbojpeg::decompress(&bytes, turbojpeg::PixelFormat::BGR).map_err(invalid)?;
            (decoded.pixels, decoded.width, decoded.height)
        } else {
            preprocess::decode_png(&bytes, config.max_pixels)?
        };
        let tensor = detection_preprocess::prepare(&self.bgr, self.w, self.h, &config)?;
        Ok(self.send(tensor, "det"))
    }
    fn send(&mut self, t: preprocess::PreparedTensor, role: &str) -> Value {
        self.tensor = t.values;
        json!({"role":role,"shape":t.shape,"ptr":self.tensor.as_ptr() as usize,"len":self.tensor.len()})
    }
    fn detect(&mut self, h: usize, w: usize, gpu: bool) -> Result<(), Error> {
        let mut boxes = detection::boxes(
            &self.tensor,
            w,
            h,
            self.w,
            self.h,
            &detection::Config::body(),
        )?;
        detection::sort_reading_order(&mut boxes);
        let mut remaining = MAX;
        for item in &boxes {
            let crop = crop::pipeline_quadrilateral(
                &self.bgr,
                self.w,
                self.h,
                item.points,
                remaining.min(16_000_000),
            )?;
            remaining = remaining
                .checked_sub(crop.width * crop.height)
                .ok_or_else(|| invalid("Crop budget"))?;
            self.crops.push(Image {
                bgr: crop.bgr,
                width: crop.width,
                height: crop.height,
            });
        }
        self.bgr = Vec::new();
        let sizes: Vec<_> = self.crops.iter().map(|c| [c.width, c.height]).collect();
        self.batches = recognition_batch::plan(&sizes, 6, MAX)?.into();
        // Merge only equally padded batches. Changing the padded width can
        // change the CTC result. Bound GPU activations by total input width.
        if gpu {
            let mut merged = std::collections::VecDeque::<Batch>::new();
            for batch in self.batches.drain(..) {
                if let Some(last) = merged.back_mut() {
                    let count = last.indices.len() + batch.indices.len();
                    if last.width == batch.width && count <= 18 && count * batch.width <= 5760 {
                        last.indices.extend(batch.indices);
                        continue;
                    }
                }
                merged.push_back(batch);
            }
            self.batches = merged;
        }
        self.lines.resize_with(boxes.len(), || None);
        self.boxes = boxes;
        Ok(())
    }
    fn decode(&mut self, steps: usize, classes: usize, alphabet: &[String]) -> Result<(), Error> {
        let batch = self
            .batches
            .pop_front()
            .ok_or_else(|| invalid("Missing batch"))?;
        let decoded = if classes == 0 {
            let count = batch.indices.len().checked_mul(steps).ok_or_else(|| invalid("CTC size"))?;
            if count == 0 || count > MAX / 2 || self.tensor.len() != 2 * count {
                return Err(invalid("Invalid compact OCR shape"));
            }
            let (ids, scores) = self.tensor.split_at(count);
            if ids.iter().any(|v| !v.is_finite() || v.fract() != 0.) {
                return Err(invalid("Invalid compact OCR indices"));
            }
            let ids: Vec<i64> = ids.iter().map(|&v| v as i64).collect();
            ctc::decode_compact(batch.indices.len(), steps, &ids, scores, alphabet)?
        } else {
            ctc::decode(batch.indices.len(), steps, classes, &self.tensor, alphabet)?
        };
        for (index, line) in batch.indices.into_iter().zip(decoded) {
            self.lines[index] = Some(line);
        }
        Ok(())
    }
    fn next(&mut self) -> Result<Value, Error> {
        if let Some(batch) = self.batches.front() {
            let t = recognition_batch::prepare(&self.crops, batch, MAX)?;
            return Ok(self.send(t, "rec"));
        }
        let lines=self.lines.iter().zip(&self.boxes).map(|(line,b)|{
        let line=line.as_ref().ok_or_else(||invalid("Missing recognition"))?;
        Ok(json!({"text":line.text,"confidence":line.confidence,"points":b.points,"detection_score":b.score}))
    }).collect::<Result<Vec<_>,Error>>()?;
        Ok(json!({"lines":lines,"width":self.w,"height":self.h}))
    }
}
#[no_mangle]
pub extern "C" fn ocr_reserve(kind: u32, len: usize) -> *mut u8 {
    STATE.with_borrow_mut(|s| {
        if kind == 0 {
            if len > 64_000_000 {
                return std::ptr::null_mut();
            }
            s.page.input.resize(len, 0);
            s.page.input.as_mut_ptr()
        } else {
            if len > MAX {
                return std::ptr::null_mut();
            }
            s.page.tensor.resize(len, 0.);
            s.page.tensor.as_mut_ptr().cast()
        }
    })
}
#[no_mangle]
pub extern "C" fn ocr_release() {
    STATE.with_borrow_mut(|s| s.page = Page::default());
}
#[no_mangle]
pub extern "C" fn ocr_length() -> usize {
    STATE.with_borrow(|s| s.page.output.len())
}
#[no_mangle]
pub extern "C" fn ocr_step(stage: u32, a: usize, b: usize) -> *const u8 {
    STATE.with_borrow_mut(|s| {
        let page = &mut s.page;
        let result = (|| match stage {
            0 => page.prepare(),
            1 | 5 => {
                page.detect(a, b, stage == 5)?;
                page.next()
            }
            2 => {
                page.decode(a, b, &s.alphabet)?;
                page.next()
            }
            3 => {
                let keys = std::str::from_utf8(&page.input).map_err(invalid)?;
                s.alphabet = std::iter::once("blank")
                    .chain(keys.lines())
                    .chain(std::iter::once(" "))
                    .map(str::to_owned)
                    .collect();
                Ok(Value::Null)
            }
            #[cfg(debug_assertions)]
            4 => Ok(json!(recognition_batch::plan(&[[80, 32]; 12], 6, MAX)?)),
            _ => Err(invalid("Unknown stage")),
        })()
        .unwrap_or_else(|e| json!({"error":{"code":e.code,"message":e.message}}));
        page.output = serde_json::to_vec(&result).unwrap();
        page.output.as_ptr()
    })
}
