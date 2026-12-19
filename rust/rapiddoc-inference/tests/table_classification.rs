use rapiddoc_core::ErrorCode;
use rapiddoc_inference::table_classification::{decode, prepare_bgr, OutputType, Variant};

#[test]
fn unsupported_classifier_is_rejected() {
    assert!(Variant::parse("unknown").is_err());
}

#[test]
fn probabilities_are_not_softmaxed_twice_and_ties_choose_wired() {
    let p = decode(&[0.9, 0.1], OutputType::Probabilities).unwrap();
    assert_eq!((p.label, p.score), ("wired", 0.9f32 as f64));
    assert!(p.score < 0.9);
    assert_eq!(
        decode(&[0.5, 0.5], OutputType::Probabilities)
            .unwrap()
            .label,
        "wired"
    );
    assert_eq!(
        decode(&[-f32::MAX, f32::MAX], OutputType::Logits)
            .unwrap()
            .score,
        1.
    );
    assert_eq!(
        decode(&[2., -1.], OutputType::Probabilities)
            .err()
            .unwrap()
            .code,
        ErrorCode::InvalidInput
    );
    assert!(decode(&[f32::NAN, 0.], OutputType::Logits).is_err());
}
#[test]
fn resize_and_tensor_budgets_are_checked_before_work() {
    assert_eq!(
        prepare_bgr(&vec![0; 3 * 256], 1, 256, 16000000)
            .err()
            .unwrap()
            .code,
        ErrorCode::ResourceLimit
    );
    assert_eq!(
        prepare_bgr(&[255; 3], 1, 1, 10).err().unwrap().code,
        ErrorCode::ResourceLimit
    );
    assert_eq!(
        prepare_bgr(&[255; 2], 1, 1, 16000000).err().unwrap().code,
        ErrorCode::InvalidInput
    );
}
