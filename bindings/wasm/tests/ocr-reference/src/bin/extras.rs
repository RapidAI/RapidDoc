use rapiddoc_inference::{Model, Device, table_structure::Variant};
use serde_json::{Value, json};
use std::{env, fs, path::Path};
fn main() {
    let runtime = env::args().nth(1).unwrap();
    let m: Value =
        serde_json::from_slice(&fs::read("../../rust/rapiddoc-inference/models.json").unwrap())
            .unwrap();
    let mut results = json!({});
    for (role, key, file) in [
        ("orientation", "rapid_orientation", "tests/ocr/rotate.png"),
        ("table", "slanet_plus", "../../demo/images/table_04.png"),
        (
            "seal",
            "pp_ocrv4_mobile_seal_det",
            "../../demo/images/seal_text_det.png",
        ),
        (
            "formula",
            "rapid_formula_m",
            "../../demo/images/formula.png",
        ),
    ] {
        let spec = &m["models"][key];
        let mut model = Model::load(
            Path::new(&runtime),
            &Path::new("target/models").join(spec["filename"].as_str().unwrap()),
            spec["sha256"].as_str().unwrap(),
            Device::Cpu,
            1,
            32_000_000,
        )
        .unwrap();
        let input = fs::read(file).unwrap();
        let value = match role {
            "orientation" => json!(model.classify_orientation_png(&input).unwrap()),
            "table" => json!(model
                .table_structure_png(&input, Variant::SlanetPlus)
                .unwrap()),
            "seal" => json!(model.detect_seal_png(&input).unwrap()),
            _ => json!(model.recognize_formula_batch_png(&[input], 1).unwrap()),
        };
        println!("{role} {}", value.to_string().len());
        results[role] = json!({"file":file,"model":spec,"expected":value});
        fs::write(
            "target/extras-native.json",
            serde_json::to_string_pretty(&results).unwrap(),
        )
        .unwrap();
    }
}
