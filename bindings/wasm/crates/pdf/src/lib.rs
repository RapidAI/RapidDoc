use pdfium_render::prelude::*;
use wasm_bindgen::prelude::*;
use serde_json::json;
#[wasm_bindgen]
pub fn preview(data: &[u8]) -> Result<String, String> {
    let api = Pdfium::bind_to_system_library().map_err(|e| format!("{e:?}"))?;
    unsafe {
        api.FPDF_InitLibrary();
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
        api.FPDF_DestroyLibrary();
        result
    }
}
include!(concat!(env!("OUT_DIR"), "/modules.rs"));
mod symbols;
use rapiddoc_core::{Error, ErrorCode, Limits};
use std::path::Path;
fn error(message: &str) -> Error {
    Error {
        code: ErrorCode::CorruptDocument,
        message: message.into(),
    }
}
fn with_raw<T>(
    _: &Path,
    op: impl FnOnce(&dyn PdfiumLibraryBindings) -> Result<T, Error>,
) -> Result<T, Error> {
    let api = Pdfium::bind_to_system_library().map_err(|_| error("PDFium unavailable"))?;
    op(api.as_ref())
}
fn with_raw_symbols<T>(
    p: &Path,
    op: impl FnOnce(&dyn PdfiumLibraryBindings, &symbols::Library) -> Result<T, Error>,
) -> Result<T, Error> {
    with_raw(p, |api| op(api, &symbols::Library))
}
fn page_count(
    p: &Path,
    data: &[u8],
    password: Option<&str>,
    limits: &Limits,
) -> Result<usize, Error> {
    limits.check_input(data)?;
    with_raw(p, |api| unsafe {
        let doc = api.FPDF_LoadMemDocument64(data, password);
        if doc.is_null() {
            return Err(error("Cannot open PDF"));
        }
        let n = api.FPDF_GetPageCount(doc);
        api.FPDF_CloseDocument(doc);
        if n <= 0 || n as usize > limits.max_pages {
            return Err(error("Invalid page count"));
        }
        Ok(n as usize)
    })
}
fn initialized<T>(op: impl FnOnce() -> Result<T, Error>) -> Result<T, String> {
    with_raw(Path::new(""), |api| unsafe {
        api.FPDF_InitLibrary();
        let result = op();
        api.FPDF_DestroyLibrary();
        result
    })
    .map_err(|e| e.message)
}
#[wasm_bindgen]
pub fn evidence(data: &[u8], index: usize) -> Result<String, String> {
    let p = Path::new("");
    let limits = Limits::pdf_host();
    initialized(|| {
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
    initialized(|| {
        let count = page_count(p, data, None, &Limits::pdf_host())?;
        if first >= last.unwrap_or(count) || last.unwrap_or(count) > count {
            return Err(error("Invalid page range"));
        }
        let result = classification::classify(p, data, first, last);
        if let Some(e) = result["error"].as_str() {
            return Err(error(e));
        }
        Ok(json!({"count":count,"classification":result}).to_string())
    })
}
#[wasm_bindgen]
pub fn raster(data: &[u8], index: usize) -> Result<Vec<u8>, String> {
    initialized(|| {
        let page = render::render_pipeline_page(
            Path::new(""),
            data,
            index,
            200.,
            16_000_000,
            None,
            &Limits::pdf_host(),
            false,
        )?
        .0;
        SCALE.set(page.scale);
        Ok(page.png)
    })
}

#[wasm_bindgen]
pub fn text_page(data: &[u8], index: usize) -> Result<String, String> {
    initialized(|| {
        let page =
            legacy_chars::read_page(Path::new(""), data, index, None, false, &Limits::pdf_host())?;
        Ok(json!(page).to_string())
    })
}

thread_local! {static SCALE:std::cell::Cell<f64>=const{std::cell::Cell::new(0.)};}
#[wasm_bindgen]
pub fn last_scale() -> f64 {
    SCALE.get()
}
