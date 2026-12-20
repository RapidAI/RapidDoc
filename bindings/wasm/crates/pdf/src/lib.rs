use wasm_bindgen::prelude::*;
use serde_json::json;
#[wasm_bindgen]
pub fn preview(data: &[u8]) -> Result<String, String> {
    with_raw(Path::new(""), |api| unsafe {
        let doc = api.FPDF_LoadMemDocument64(data, None);
        let result = (|| {
            if doc.is_null() {
                return Err("load".into());
            }
            let count = api.FPDF_GetPageCount(doc);
            let page = api.FPDF_LoadPage(doc, 0);
            if page.is_null() {
                return Err("page".into());
            }
            let bmp = api.FPDFBitmap_Create(320, 416, 0);
            if bmp.is_null() {
                api.FPDF_ClosePage(page);
                return Err("bitmap".into());
            }
            api.FPDFBitmap_FillRect(bmp, 0, 0, 320, 416, 0xffffffff);
            api.FPDF_RenderPageBitmap(bmp, page, 0, 0, 320, 416, 0, 0);
            let bytes = api.FPDFBitmap_GetBuffer_as_vec(bmp);
            api.FPDFBitmap_Destroy(bmp);
            api.FPDF_ClosePage(page);
            Ok(json!({"count":count,"bytes":bytes.len(),"ink":bytes.iter().filter(|v|**v<245).count()}).to_string())
        })();
        if !doc.is_null() {
            api.FPDF_CloseDocument(doc)
        }
        result.map_err(|e: String| error(&e))
    }).map_err(|e| e.message)
}
use rapiddoc_pdf::{character_primitives, image_infos, parsed_document, with_raw};
use rapiddoc_core::{Error, ErrorCode, Limits};
use std::path::Path;
use rapiddoc::pdf_source::{PdfSource, DEFAULT_DPI};
fn error(message: &str) -> Error {
    Error {
        code: ErrorCode::CorruptDocument,
        message: message.into(),
    }
}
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
#[wasm_bindgen]
pub fn classify(data: &[u8], first: usize, last: Option<usize>) -> Result<String, String> {
    let p = Path::new("");
    pdf_result(|| {
        let source = PdfSource::new(p, data);
        let count = source.page_count().map_err(|_| error("Cannot open PDF"))?;
        let end = last.unwrap_or(count);
        if first >= end || end > count {
            return Err(error("Invalid page range"));
        }
        let result = source.classify_windows(first..end)?;
        Ok(json!({"count":count,"classification":result}).to_string())
    })
}
#[wasm_bindgen]
pub fn raster(data: &[u8], index: usize) -> Result<Vec<u8>, String> {
    pdf_result(|| {
        let page = PdfSource::new(Path::new(""), data)
            .render(index, DEFAULT_DPI, false)?
            .0;
        SCALE.set(page.scale);
        Ok(page.png)
    })
}

#[wasm_bindgen]
pub fn text_page(data: &[u8], index: usize) -> Result<String, String> {
    pdf_result(|| PdfSource::new(Path::new(""), data).text(index).map(|v| v.to_string()))
}

thread_local! {static SCALE:std::cell::Cell<f64>=const{std::cell::Cell::new(0.)};}
#[wasm_bindgen]
pub fn last_scale() -> f64 {
    SCALE.get()
}

#[wasm_bindgen]
pub fn analyze_page(
    data: &[u8],
    index: usize,
    scale: f64,
    regions: &str,
    tables: bool,
) -> Result<String, String> {
    let regions = serde_json::from_str(regions).map_err(|e| e.to_string())?;
    pdf_result(|| {
        PdfSource::new(Path::new(""), data)
            .analyze_page(index, scale, regions, tables)
            .map(|v| v.to_string())
    })
}

/// Browser workers emit one assembled page per batch. Merge in source order.
#[wasm_bindgen]
pub fn finish_document(pages: &str) -> Result<String, String> {
    let pages: Vec<serde_json::Value> = serde_json::from_str(pages).map_err(|e| e.to_string())?;
    if pages.is_empty() || pages.len() > 1000 {
        return Err("Invalid document page count".into());
    }
    pdf_result(|| {
        rapiddoc::legacy_page::with_host_page_budget(|| {
            let multiple = pages.len() > 1;
            let mut pages = rapiddoc::document_output::merge(pages, multiple)?;
            let (markdown, content) =
                rapiddoc::document_output::render(&mut pages, "mm_markdown", "images", None)?;
            let mut out = json!({});
            out["middle_json"] = pages;
            out["markdown"] = markdown;
            out["content_list_json"] = content;
            Ok(out.to_string())
        })
    })
}
