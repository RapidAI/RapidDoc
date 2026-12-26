//! Small checked-in references. A missing or damaged fixture must fail the test.
use flate2::read::GzDecoder;
use serde_json::Value;
use std::{fs::File, path::Path};

pub fn load(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/rust_core")
        .join(format!("{name}.json.gz"));
    let file = File::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_reader(GzDecoder::new(file))
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}
