use rapiddoc_inference::registry::{cached, Descriptor};
use serde_json::json;
use std::{path::Path, sync::Arc};

#[test]
fn shared_arena_cache_policy_and_independent_model_outputs() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    use sha2::{Digest, Sha256};
    let runtime = test_ort::library();
    let descriptor = |index: usize, shared: Option<bool>| -> Descriptor {
        let model = root.join(format!("tests/fixtures/rust_core/scale{}.onnx", index + 2));
        let sha = format!("{:x}", Sha256::digest(std::fs::read(&model).unwrap()));
        serde_json::from_value(json!({
            "runtime":runtime, "model":model, "sha256":sha, "threads":1,
            "cpu_shared_arena":shared
        })).unwrap()
    };
    let separate = cached(&descriptor(0, None)).unwrap();
    let a = cached(&descriptor(0, Some(true))).unwrap();
    let b = cached(&descriptor(1, Some(true))).unwrap();
    assert!(!Arc::ptr_eq(&a, &separate));
    assert!(!Arc::ptr_eq(&a, &b));
    assert!(Arc::ptr_eq(
        &a,
        &cached(&descriptor(0, Some(true))).unwrap()
    ));
    let check = |model: &rapiddoc_inference::registry::Shared, multiplier: f32| {
        let out = model
            .lock()
            .unwrap()
            .run(vec![1, 4], vec![1., 2., 3., 4.])
            .unwrap();
        assert_eq!(
            out["y"].values,
            vec![
                multiplier,
                2. * multiplier,
                3. * multiplier,
                4. * multiplier
            ]
        );
    };
    check(&a, 2.);
    check(&b, 3.);
    check(&separate, 2.);
    drop(a);
    check(&b, 3.);
    drop(b);
    let reopened = cached(&descriptor(0, Some(true))).unwrap();
    check(&reopened, 2.);
}

#[path = "../../test_support/ort.rs"]
mod test_ort;
