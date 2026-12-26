use rapiddoc_inference::registry::{cached, Descriptor};
use serde_json::json;
use std::{path::Path, sync::Arc};
#[test]
fn cpu_policy_is_part_of_cache_identity_and_preserves_outputs() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    use sha2::{Digest, Sha256};
    let model = root.join("tests/fixtures/rust_core/scale2.onnx");
    let sha = format!("{:x}", Sha256::digest(std::fs::read(&model).unwrap()));
    let base: Descriptor = serde_json::from_value(json!({
        "runtime":test_ort::library(), "model":model, "sha256":sha, "threads":1
    })).unwrap();
    let original = cached(&base).unwrap();
    assert!(Arc::ptr_eq(&original, &cached(&base).unwrap()));
    let mut sleeping = base.clone();
    sleeping.cpu_spinning = Some(false);
    let a = cached(&sleeping).unwrap();
    assert!(!Arc::ptr_eq(&original, &a));
    assert!(Arc::ptr_eq(&a, &cached(&sleeping).unwrap()));
    let mut dynamic = base.clone();
    dynamic.cpu_dynamic_block_base = Some(4);
    let b = cached(&dynamic).unwrap();
    assert!(!Arc::ptr_eq(&original, &b));
    assert!(!Arc::ptr_eq(&a, &b));
    let mut combined = sleeping.clone();
    combined.cpu_dynamic_block_base = Some(4);
    let c = cached(&combined).unwrap();
    assert!(!Arc::ptr_eq(&a, &c));
    assert!(!Arc::ptr_eq(&b, &c));
    let mut stopping = base.clone();
    stopping.cpu_force_spinning_stop = Some(true);
    let d = cached(&stopping).unwrap();
    assert!(!Arc::ptr_eq(&original, &d));
    assert!(!Arc::ptr_eq(&a, &d));
    assert!(Arc::ptr_eq(&d, &cached(&stopping).unwrap()));
    for model in [&original, &a, &b, &c, &d] {
        let out = model
            .lock()
            .unwrap()
            .run(vec![1, 4], vec![1., 2., 3., 4.])
            .unwrap();
        assert_eq!(out["y"].shape, [1, 4]);
        assert_eq!(out["y"].values, [2., 4., 6., 8.]);
    }
    let mut invalid = base;
    invalid.cpu_dynamic_block_base = Some(i32::MAX as usize + 1);
    assert!(cached(&invalid).is_err());
}

#[path = "../../test_support/ort.rs"]
mod test_ort;
