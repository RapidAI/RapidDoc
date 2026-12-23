//! One PDFium owner per Worker. The JS host binds the module before the first call.
use super::*;
use std::cell::OnceCell;
pub(super) mod symbols;

struct Runtime {
    pdfium: Pdfium,
    raw: Box<dyn PdfiumLibraryBindings>,
}
thread_local! {
    static RUNTIME: OnceCell<Runtime> = const { OnceCell::new() };
}

fn with_state<T>(operation: impl FnOnce(&Runtime) -> Result<T, Error>) -> Result<T, Error> {
    RUNTIME.with(|slot| {
        if slot.get().is_none() {
            // Both bindings must be acquired before Pdfium::new registers the singleton.
            let bind = || {
                Pdfium::bind_to_system_library().map_err(|e| Error {
                    code: ErrorCode::RuntimeUnavailable,
                    message: e.to_string(),
                })
            };
            let raw = bind()?;
            let pdfium = Pdfium::new(bind()?);
            slot.get_or_init(|| Runtime { pdfium, raw });
        }
        operation(slot.get().expect("initialized PDFium"))
    })
}

pub(super) fn with_runtime<T>(
    _: &Path,
    op: impl FnOnce(&Pdfium) -> Result<T, Error>,
) -> Result<T, Error> {
    with_state(|runtime| op(&runtime.pdfium))
}

pub fn with_raw<T>(
    _: &Path,
    op: impl FnOnce(&dyn PdfiumLibraryBindings) -> Result<T, Error>,
) -> Result<T, Error> {
    with_state(|runtime| op(runtime.raw.as_ref()))
}

pub(super) fn with_raw_symbols<T>(
    path: &Path,
    op: impl FnOnce(&dyn PdfiumLibraryBindings, &symbols::Library) -> Result<T, Error>,
) -> Result<T, Error> {
    with_raw(path, |api| op(api, &symbols::Library))
}

// Each pinned allocation has exactly one owner. The registry is thread-local,
// like PDFium itself. Only immutable, whole-buffer, passwordless reads borrow.
type Key = (*const u8, usize);
thread_local! {
    static DOCUMENTS: std::cell::RefCell<std::collections::HashMap<Key, FPDF_DOCUMENT>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

pub(super) fn borrowed(bytes: &[u8]) -> Option<FPDF_DOCUMENT> {
    DOCUMENTS.with(|docs| docs.borrow().get(&(bytes.as_ptr(), bytes.len())).copied())
}

pub(super) fn owns(handle: FPDF_DOCUMENT) -> bool {
    DOCUMENTS.with(|docs| docs.borrow().values().any(|&doc| doc == handle))
}

pub struct BrowserDocument {
    data: Box<[u8]>,
    handle: FPDF_DOCUMENT,
}

impl BrowserDocument {
    pub fn open(data: Box<[u8]>) -> Result<Self, Error> {
        Limits::pdf_host().check_input(&data)?;
        // The boxed bytes remain stable until Drop closes the document.
        let handle = with_raw(Path::new(""), |api| unsafe {
            Ok(api.FPDF_LoadMemDocument64(&data, None))
        })?;
        if handle.is_null() {
            return Err(Error { code: ErrorCode::CorruptDocument, message: "Cannot open PDF".into() });
        }
        DOCUMENTS.with(|docs| docs.borrow_mut().insert((data.as_ptr(), data.len()), handle));
        Ok(Self { data, handle })
    }

    pub fn bytes(&self) -> &[u8] {
        &self.data
    }
}

impl Drop for BrowserDocument {
    fn drop(&mut self) {
        DOCUMENTS.with(|docs| docs.borrow_mut().remove(&(self.data.as_ptr(), self.data.len())));
        let _ = with_raw(Path::new(""), |api| {
            unsafe { api.FPDF_CloseDocument(self.handle) };
            Ok(())
        });
    }
}
