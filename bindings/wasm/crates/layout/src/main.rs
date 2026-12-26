use rapiddoc_core::{Error, ErrorCode};
use std::{cell::RefCell, path::Path, collections::BTreeMap};
use serde_json::{Value, json};
#[allow(dead_code)]
#[path = "../../../../../rust/rapiddoc-inference/src/ocr/preprocess.rs"]
mod preprocess;
#[path = "../../../../../rust/rapiddoc-inference/src/layout/mod.rs"]
mod layout;
#[allow(dead_code, unused_variables)]
mod layout_geos {
    include!(concat!(env!("OUT_DIR"), "/geos.rs"));
}
#[allow(dead_code)]
mod named {
    include!(concat!(env!("OUT_DIR"), "/named.rs"));
}
#[path = "../../../../../rust/rapiddoc-inference/src/layout/rectify.rs"]
mod layout_rectify;
#[path = "../../../../../rust/rapiddoc-inference/src/layout/v4.rs"]
mod v4;
fn error(code: ErrorCode, value: impl std::fmt::Display) -> Error {
    Error {
        code,
        message: value.to_string(),
    }
}
#[derive(Default)]
struct Page {
    assets: Vec<legacy_page::assets::Asset>,
    request: Vec<u8>,
    png: Vec<u8>,
    keys: Vec<u8>,
    width: usize,
    height: usize,
    input: Vec<f32>,
    rows: Vec<f32>,
    count: Vec<i32>,
    queries: Vec<i64>,
    relative: Vec<f32>,
    successor: Vec<f32>,
    roll: Vec<f32>,
    output: Vec<u8>,
}
thread_local! {static PAGE:RefCell<Page>=RefCell::default();}
fn buffer<T: Default + Clone>(v: &mut Vec<T>, n: usize, max: usize) -> usize {
    if n > max {
        return 0;
    }
    v.resize(n, T::default());
    v.as_mut_ptr() as usize
}
#[no_mangle]
pub fn reserve(kind: u32, n: usize) -> usize {
    PAGE.with_borrow_mut(|p| match kind {
        0 => buffer(&mut p.rows, n, 3000),
        1 => buffer(&mut p.count, n, 1),
        2 => buffer(&mut p.queries, n, 300),
        3 => buffer(&mut p.relative, n, 90000),
        4 => buffer(&mut p.successor, n, 90000),
        5 => buffer(&mut p.roll, n, 5),
        8 => buffer(&mut p.request, n, 32000000),
        6 => buffer(&mut p.png, n, 64000000),
        7 => buffer(&mut p.keys, n, 65536),
        _ => 0,
    })
}
// PDFium emits opaque RGB8. Keep that buffer instead of expanding to RGBA,
// compositing onto white and swapping channels twice. The decoder reports
// RGBA for RGB inputs with a transparent colour (tRNS).
fn page_rgb(png: &[u8]) -> Result<(Vec<u8>, usize, usize), Error> {
    use image::{ImageDecoder, ImageFormat, ImageReader};
    if png.get(24..26) == Some(&[8, 2]) {
        let decoder = ImageReader::with_format(std::io::Cursor::new(png), ImageFormat::Png)
            .into_decoder()
            .map_err(|e| error(ErrorCode::InvalidInput, e))?;
        if decoder.color_type() == image::ColorType::Rgb8 {
            let (w, h) = decoder.dimensions();
            let count = preprocess::check_size(w as usize, h as usize, 16_000_000)?;
            let mut rgb = vec![0; count * 3];
            decoder.read_image(&mut rgb).map_err(|e| error(ErrorCode::InvalidInput, e))?;
            return Ok((rgb, w as usize, h as usize));
        }
    }
    let (mut bgr, w, h) = preprocess::decode_png(png, 16_000_000)?;
    for pixel in bgr.chunks_exact_mut(3) {
        pixel.swap(0, 2);
    }
    Ok((bgr, w, h))
}

impl Page {
    fn process(&mut self, step: u32) -> Result<Value, Error> {
        if step == 3 {
            let req: Value = serde_json::from_slice(&self.request)
                .map_err(|e| error(ErrorCode::InvalidInput, e))?;
            let out = export::page(&req, &self.png)?;
            self.assets = out.assets;
            let mut doc = out.document;
            doc["assets"] = Value::Array(
                self.assets
                    .iter()
                    .map(|a| json!({"name":a.name,"ptr":a.png.as_ptr() as usize,"len":a.png.len()}))
                    .collect(),
            );
            return Ok(doc);
        }
        if step == 0 {
            let (rgb, w, h) = page_rgb(&self.png)?;
            self.width = w;
            self.height = h;
            self.input = layout::prepare_rgb(&rgb, w, h, 800, 800, 32000000)?.values;
            return Ok(json!({"ptr":self.input.as_ptr() as usize,"width":w,"height":h}));
        }
        if step == 2 {
            let g = layout_geos::Context::load(Path::new(""))?;
            let rect = [[0., 0.], [10., 0.], [10., 10.], [0., 10.]];
            let overlap = g.overlap(
                &rect,
                &[[5., 5.], [15., 5.], [15., 15.], [5., 15.]],
                "union",
            )?;
            let invalid = g.overlap(
                &rect,
                &[[0., 0.], [10., 10.], [0., 10.], [10., 0.]],
                "union",
            )?;
            return Ok(json!({"overlap":overlap,"invalid":invalid}));
        }
        use named::OutputRef::*;
        let q = self.queries.len() as i64;
        let m = [1, q, q];
        let r = [self.rows.len() as i64 / 10, 10];
        let shape = [1, q];
        if self.relative.len() != self.queries.len().pow(2)
            || self.relative.len() != self.successor.len()
            || self.rows.len() % 10 != 0
        {
            return Err(error(ErrorCode::InvalidInput, "Invalid shape"));
        }
        let outputs = BTreeMap::from([
            (
                "fetch_name_0".into(),
                Float32 {
                    shape: &r,
                    values: &self.rows,
                },
            ),
            (
                "fetch_name_1".into(),
                Int32 {
                    shape: &[1],
                    values: &self.count,
                },
            ),
            (
                "fetch_name_2".into(),
                Int64 {
                    shape: &shape,
                    values: &self.queries,
                },
            ),
            (
                "fetch_name_3".into(),
                Float32 {
                    shape: &m,
                    values: &self.relative,
                },
            ),
            (
                "fetch_name_4".into(),
                Float32 {
                    shape: &m,
                    values: &self.successor,
                },
            ),
            (
                "fetch_name_5".into(),
                Float32 {
                    shape: &[1, 5],
                    values: &self.roll,
                },
            ),
        ]);
        let labels = std::str::from_utf8(&self.keys)
            .map_err(|e| error(ErrorCode::InvalidInput, e))?
            .lines()
            .collect::<Vec<_>>();
        let (regions, turns) = v4::decode(
            outputs,
            &labels,
            self.width,
            self.height,
            0.3,
            "auto",
            Some(Path::new("")),
        )?;
        Ok(json!({"regions":regions,"turns":turns}))
    }
}
#[no_mangle]
pub fn run_layout(stage: u32) -> usize {
    PAGE.with_borrow_mut(|p| {
        let v = p
            .process(stage)
            .unwrap_or_else(|e| json!({"error":e.message}));
        p.output = serde_json::to_vec(&v).unwrap();
        p.output.as_ptr() as usize
    })
}
#[no_mangle]
pub fn result_len() -> usize {
    PAGE.with_borrow(|p| p.output.len())
}
#[no_mangle]
pub fn release_page() {
    PAGE.with_borrow_mut(|p| *p = Page::default())
}
fn main() {}
include!(concat!(env!("OUT_DIR"), "/assembly.rs"));
extern crate self as rapiddoc_inference;
// Optional native classifier is unavailable here. The original renderer
// handles this error with its built-in plain-text code fallback.
pub mod magika {
    pub fn language(_: &str, _: Option<&std::path::Path>) -> Result<String, ()> {
        Err(())
    }
}

#[allow(dead_code)]
#[path = "../../../../../rust/rapiddoc/src/pipeline/recovery.rs"]
mod recovery;
#[path = "../../../../../rust/rapiddoc/src/document_output.rs"]
mod document_output;
mod export;
mod regions;
#[allow(dead_code)]
#[path = "../../../../../rust/rapiddoc-inference/src/table/transformer/structure.rs"]
mod table_transformer;
#[allow(dead_code)]
#[path = "../../../../../rust/rapiddoc/src/region_flow.rs"]
mod region_flow;
#[allow(dead_code)]
#[path = "../../../../../rust/rapiddoc/src/pipeline/table_fallback.rs"]
mod table_fallback;
