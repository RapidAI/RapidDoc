use rapiddoc_office::convert::parse_document;
use serde_json::json;
use std::{cell::RefCell, sync::Arc};

// One request at a time per Worker. Pointers belong to the current request
// and are invalidated by release or the next reserve.
#[derive(Default)]
struct Request {
    input: Vec<u8>,
    output: Vec<u8>,
    assets: Vec<Arc<[u8]>>,
}

thread_local! {
    static REQUEST: RefCell<Request> = RefCell::default();
}

#[no_mangle]
pub extern "C" fn rd_release() {
    REQUEST.with(|slot| slot.replace(Request::default()));
}

#[no_mangle]
pub extern "C" fn rd_reserve(len: usize) -> *mut u8 {
    rd_release();
    REQUEST.with_borrow_mut(|request| {
        if request.input.try_reserve_exact(len).is_err() {
            return std::ptr::null_mut();
        }
        request.input.resize(len, 0);
        request.input.as_mut_ptr()
    })
}

#[no_mangle]
pub extern "C" fn rd_parse() -> *const u8 {
    REQUEST.with_borrow_mut(|request| {
        let input = Arc::from(std::mem::take(&mut request.input));
        let result = parse_document(
            input,
            "mm_markdown",
            "images",
            &Default::default(),
            false,
            None,
        );
        request.assets.clear();
        let response = match result {
            Ok(doc) => {
                let assets: Vec<_> = doc
                    .assets
                    .iter()
                    .map(|(name, bytes)| {
                        request.assets.push(bytes.clone());
                        (name, bytes.as_ptr() as usize, bytes.len())
                    })
                    .collect();
                json!({"document":doc, "assets":assets})
            }
            Err(e) => json!({"error":{"code":e.kind.code(),"message":e.message}}),
        };
        request.output = serde_json::to_vec(&response).expect("JSON value");
        request.output.as_ptr()
    })
}

#[no_mangle]
pub extern "C" fn rd_length() -> usize {
    REQUEST.with_borrow(|request| request.output.len())
}

fn main() {}
