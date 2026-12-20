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
