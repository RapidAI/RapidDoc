use rapiddoc::{legacy_page, legacy_paragraphs, processing};
#[path = "../crates/layout/src/export.rs"]
mod export;
use std::{env, fs};
fn main() {
    let a: Vec<_> = env::args().collect();
    let read =
        |path: &str| serde_json::from_slice::<serde_json::Value>(&fs::read(path).unwrap()).unwrap();
    let regions = read("tests/layout/columns.png.json");
    let ocr = read(&a[1]);
    let page = &ocr["tests/layout/columns.png"];
    let lines=page["lines"].as_array().unwrap().iter().zip(page["boxes"].as_array().unwrap()).map(|(l,b)|serde_json::json!({"text":l["text"],"confidence":l["confidence"],"points":b["points"]})).collect::<Vec<_>>();
    let req = serde_json::json!({"width":992,"height":1320,"index":0,"scale":1,"geos":a[2],"regions":regions["regions"],"lines":lines});
    let out = export::page(&req, &fs::read("tests/layout/columns.png").unwrap()).unwrap();
    fs::write(
        "target/columns-native.md",
        out.document["markdown"].as_str().unwrap(),
    )
    .unwrap();
}
