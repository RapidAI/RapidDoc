use rapiddoc_inference::{
    Model, Device,
    recognition_batch::{self, Image},
    crop, preprocess,
};
use serde_json::json;
use std::{env, fs, path::Path};

fn main() {
    let args: Vec<_> = env::args().collect();
    let manifest: serde_json::Value =
        serde_json::from_str(include_str!("../../../build/versions.json")).unwrap();
    let load = |role: &str| {
        let m = &manifest["models"][format!("pp_ocrv6_{role}_small")];
        Model::load(
            Path::new(&args[1]),
            &Path::new(&args[2]).join(m["filename"].as_str().unwrap()),
            m["sha256"].as_str().unwrap(),
            Device::Cpu,
            1,
            32_000_000,
        )
        .unwrap()
    };
    let mut det = load("det");
    let mut rec = load("rec");
    let mut results = serde_json::Map::new();
    for path in &args[3..] {
        let bytes = fs::read(path).unwrap();
        let (bgr, w, h) = preprocess::decode_png(&bytes, 16_000_000).unwrap();
        let boxes = match det.detect_model_png(&bytes) {
            Ok(b) => b,
            Err(e) => {
                results.insert(path.clone(), json!({"error":e.code}));
                continue;
            }
        };
        let crops = boxes
            .iter()
            .map(|b| {
                let c = crop::pipeline_quadrilateral(&bgr, w, h, b.points, 16_000_000).unwrap();
                Image {
                    width: c.width,
                    height: c.height,
                    bgr: c.bgr,
                }
            })
            .collect::<Vec<_>>();
        let lines = rec.recognize_images(&crops, 6).unwrap();
        results.insert(path.clone(), json!({"boxes":boxes,"lines":lines}));
    }
    results.insert(
        "ties".into(),
        json!(recognition_batch::plan(&[[80, 32]; 12], 6, 32_000_000).unwrap()),
    );
    println!("{}", serde_json::Value::Object(results));
}
