//! Test-only versioned expectations. Never derive expectations from Rust output.
use flate2::read::GzDecoder;
use serde_json::Value;

pub fn current(name: &str, mut reference: Value) -> Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/current_python")
        .join(format!("{name}.json.gz"));
    let file = std::fs::File::open(path).unwrap();
    let updates: Vec<(String, Vec<Value>, Vec<Value>)> =
        serde_json::from_reader(GzDecoder::new(file)).unwrap();
    assert!(!updates.is_empty());
    for (path, before, after) in updates {
        let (parent, key) = path.rsplit_once('/').unwrap();
        let field = path.split('/').nth(3).unwrap();
        assert!(matches!(
            field,
            "expected"
                | "collected"
                | "sheets"
                | "full_cells_queries"
                | "middle"
                | "exports"
                | "queries"
        ));
        assert!(before.len() <= 1 && after.len() <= 1);
        assert_eq!(reference.pointer(&path), before.first(), "{name} {path}");
        match (before.first(), after.into_iter().next()) {
            (Some(_), Some(value)) => *reference.pointer_mut(&path).unwrap() = value,
            (None, Some(value)) => {
                assert_eq!(key, "native_display_formula");
                reference.pointer_mut(parent).unwrap()[key] = value;
            }
            (Some(_), None) => {
                assert!(matches!(
                    key,
                    "failed_gutter_reason" | "failed_gutter_boundary"
                ));
                reference
                    .pointer_mut(parent)
                    .unwrap()
                    .as_object_mut()
                    .unwrap()
                    .remove(key);
            }
            _ => panic!("empty update at {path}"),
        }
    }
    reference
}
