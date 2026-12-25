use wasm_bindgen::prelude::*;
use serde_json::json;
use rapiddoc_pdf::{character_primitives, formula_primitives, image_infos, parsed_document};
use rapiddoc_core::{Error, Limits};
use std::path::Path;
use rapiddoc::pdf_source::{PdfSource, DEFAULT_DPI};
use rapiddoc::pdf_flow::{PageFlow, Recovery, Route, Step, Task};

fn pdf_result<T>(op: impl FnOnce() -> Result<T, Error>) -> Result<T, String> {
    op().map_err(|e| e.message)
}
#[wasm_bindgen]
pub fn evidence(data: &[u8], index: usize) -> Result<String, String> {
    let p = Path::new("");
    let limits = Limits::pdf_host();
    pdf_result(|| {
        parsed_document::with_scope(data, || {
            let chars =
                character_primitives::read_visible_geometry(p, data, index, None, true, &limits)?;
            let images = image_infos::read(p, data, index, None, &limits)?;
            Ok(json!({"chars":chars,"images":images}).to_string())
        })
    })
}
// One owned buffer per document worker. PDFium calls borrow the same bytes.
#[wasm_bindgen]
pub struct PdfDocument {
    data: rapiddoc_pdf::BrowserDocument,
    first: usize,
    methods: Vec<Route>,
    count: usize,
    scale: std::cell::Cell<f64>,
}

#[wasm_bindgen]
impl PdfDocument {
    #[wasm_bindgen(constructor)]
    pub fn new(data: Box<[u8]>, first: usize, last: Option<usize>) -> Result<PdfDocument, String> {
        let data = pdf_result(|| rapiddoc_pdf::BrowserDocument::open(data))?;
        let source = PdfSource::new(Path::new(""), data.bytes());
        let count = source
            .page_count()
            .map_err(|_| "Cannot open PDF".to_string())?;
        let range = rapiddoc_core::PageRange { start: first, end: last }
            .resolve(count)
            .map_err(|_| "Invalid page range")?;
        if range.is_empty() {
            return Err("Invalid page range".into());
        }
        let methods = source.routes(range);
        Ok(Self {
            data,
            first,
            methods,
            count,
            scale: std::cell::Cell::new(1.),
        })
    }

    pub fn count(&self) -> usize {
        self.count
    }

    pub fn method(&self, index: usize) -> Result<String, String> {
        index
            .checked_sub(self.first)
            .and_then(|n| self.methods.get(n))
            .map(|route| match route {
                Route::Native => "txt".into(),
                Route::Ocr => "ocr".into(),
            })
            .ok_or_else(|| "Invalid page range".into())
    }

    pub fn raster(&self, index: usize) -> Result<Vec<u8>, String> {
        self.method(index)?;
        let page = pdf_result(|| {
            PdfSource::new(Path::new(""), self.data.bytes()).render(index, DEFAULT_DPI, false)
        })?
        .0;
        self.scale.set(page.scale);
        Ok(page.png)
    }

    pub fn scale(&self) -> f64 {
        self.scale.get()
    }

    /// Extract born-digital PDF formula glyph primitives and 24x24 ink bitmaps
    /// for pixel-space formula bboxes on one page.
    pub fn formula_regions(
        &self,
        index: usize,
        pixel_bboxes_json: &str,
        img_w: f64,
        img_h: f64,
        allow_fallback: bool,
    ) -> Result<JsValue, JsValue> {
        use js_sys::{Object, Reflect, Uint8Array, JSON};
        self.method(index).map_err(|e| JsValue::from_str(&e))?;
        let pixel_bboxes: Vec<[f64; 4]> = serde_json::from_str(pixel_bboxes_json)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let extracted = pdf_result(|| {
            formula_primitives::extract_page_regions_from_pixels(
                Path::new(""),
                self.data.bytes(),
                index,
                &pixel_bboxes,
                img_w,
                img_h,
                self.scale.get(),
                allow_fallback,
                1.5,
                24,
                None,
                &Limits::pdf_host(),
            )
        })
        .map_err(|e| JsValue::from_str(&e))?;

        let mut all_bmps = Vec::new();
        let mut region_meta = Vec::with_capacity(extracted.regions.len());
        for region in extracted.regions {
            let bmp_offset = all_bmps.len();
            let bmp_len = region.bmps.len();
            all_bmps.extend_from_slice(&region.bmps);
            region_meta.push(json!({
                "nodes": region.nodes,
                "bmp_offset": bmp_offset,
                "bmp_len": bmp_len,
                "bmp_size": region.bmp_size,
                "skip_reason": region.skip_reason,
            }));
        }
        let meta = json!({
            "born_digital": extracted.born_digital,
            "gate_reason": extracted.gate_reason,
            "regions": region_meta,
        });
        let out = Object::new();
        Reflect::set(&out, &"meta".into(), &JSON::parse(&meta.to_string())?)?;
        Reflect::set(&out, &"bmps".into(), &Uint8Array::from(all_bmps.as_slice()))?;
        Ok(out.into())
    }

    pub fn indices(&self, lane: usize, lanes: usize) -> Result<Vec<u32>, String> {
        if lanes == 0 || lane >= lanes || lanes > 2 {
            return Err("Invalid PDF worker lane".into());
        }
        Ok((self.first + lane..self.first + self.methods.len())
            .step_by(lanes)
            .map(|i| i as u32)
            .collect())
    }

    /// Keep policy here, including retries. Host callbacks only execute the
    /// requested inference and assembly. No PDFium page is live across await.
    pub async fn parse_page(
        &self,
        index: usize,
        scale: f64,
        regions: String,
        settings: String,
        read: js_sys::Function,
        assemble: js_sys::Function,
    ) -> Result<JsValue, JsValue> {
        use js_sys::{Object, Reflect, JSON};
        let options: serde_json::Value =
            serde_json::from_str(&settings).map_err(|e| JsValue::from_str(&e.to_string()))?;
        let regions: serde_json::Value =
            serde_json::from_str(&regions).map_err(|e| JsValue::from_str(&e.to_string()))?;
        let route = *index.checked_sub(self.first).and_then(|i| self.methods.get(i))
            .ok_or("Invalid page range")?;
        let mut flow = PageFlow::after_layout(index, route);
        let mut plan = if flow.pending() == Some(Task::NativeText) {
            pdf_result(|| {
                PdfSource::new(Path::new(""), self.data.bytes()).analyze_page(
                    index,
                    scale,
                    regions.clone(),
                    options["table"] == true,
                )
            })?
        } else {
            json!({"tables":{}})
        };
        let mut prepare = json!({});
        let mut html = json!({});
        for region in regions.as_array().ok_or("Invalid layout regions")? {
            let Some(region_type) = region["label"].as_str().and_then(rapiddoc::region_flow::Region::from_label) else { continue };
            let kind = region_type.key();
            if options[kind] != true {
                continue;
            }
            let order = region["order"].to_string();
            if kind == "table" && plan["tables"][&order]["html"].is_string() {
                prepare["skip"][&order] = json!(true);
                html[&order] = plan["tables"][&order]["html"].clone();
            } else {
                prepare[kind] = json!(true);
            }
        }
        plan["prepare"] = prepare;
        plan["html"] = html;
        let native = JSON::parse(&plan["native"].take().to_string())?;
        let host_plan = JSON::parse(&plan.to_string())?;
        while let Some(task) = flow.pending() {
            let input = Object::new();
            if task == Task::NativeText {
                Reflect::set(&input, &"native".into(), &native)?;
            } else if task == Task::Ocr {
                if route == Route::Native {
                    Reflect::set(&input, &"supplement".into(), &native)?;
                }
                // Only release weak media on scans with no embedded text.
                if route == Route::Ocr && regions.as_array().is_some_and(|items| items.iter().any(|r| {
                    matches!(r["label"].as_str(), Some("image" | "table"))
                        && r["score"].as_f64().is_some_and(|score| score < 0.6)
                })) {
                    let facts = pdf_result(|| PdfSource::new(Path::new(""), self.data.bytes()).text(index))?;
                    if facts["blocks"].as_array().is_some_and(Vec::is_empty) {
                        Reflect::set(&input, &"scanned".into(), &JsValue::TRUE)?;
                    }
                }
                let lines = resolve(read.call0(&JsValue::UNDEFINED)?).await?;
                Reflect::set(&input, &"lines".into(), &lines)?;
            } else {
                return Err("Unexpected PDF text task".into());
            }
            let value = match assemble.call2(&JsValue::UNDEFINED, &input, &host_plan) {
                Ok(result) => resolve(result).await,
                Err(error) => Err(error),
            };
            match value {
                Err(error)
                    if task == Task::NativeText
                        && Reflect::get(&error, &"code".into())
                            .ok()
                            .and_then(|s| s.as_string())
                            .as_deref()
                            == Some("native_ocr_required") =>
                {
                    flow.missing_text();
                }
                other => {
                    let document = other?;
                    // The layout module has already checked the full-page evidence.
                    flow.finish_text(true, |_| Recovery::Complete);
                    if flow.step() != Step::Ready {
                        return Err("Incomplete PDF page text".into());
                    }
                    let out = Object::new();
                    let method = if task == Task::NativeText { "txt" } else { "ocr" };
                    Reflect::set(&out, &"document".into(), &document)?;
                    Reflect::set(&out, &"method".into(), &method.into())?;
                    return Ok(out.into());
                }
            }
        }
        Err("Incomplete PDF page text".into())
    }

}

async fn resolve(value: JsValue) -> Result<JsValue, JsValue> {
    wasm_bindgen_futures::JsFuture::from(js_sys::Promise::resolve(&value)).await
}

/// Browser workers emit one assembled page per batch. Merge in source order.
#[wasm_bindgen]
pub fn finish_document(pages: &str, first: usize, end: usize) -> Result<String, String> {
    let pages = serde_json::from_str(pages).map_err(|e| e.to_string())?;
    pdf_result(|| {
        rapiddoc::legacy_page::with_host_page_budget(|| {
            rapiddoc::document_output::finish_pdf(pages, first, end).map(|out| out.to_string())
        })
    })
}
