use rapiddoc_inference::{Device, Model, preprocess, layout_geos::Context};
use std::{env, fs, path::Path};
fn main() {
    let a: Vec<_> = env::args().collect();
    let m: serde_json::Value =
        serde_json::from_str(include_str!("../../../../build/versions.json")).unwrap();
    let mut model = Model::load(
        Path::new(&a[1]),
        Path::new(&a[2]),
        m["models"]["pp_doclayoutv4"]["sha256"].as_str().unwrap(),
        Device::Cpu,
        1,
        32000000,
    )
    .unwrap();
    let path = Path::new(&a[3]);
    let (mut rgb, w, h) = preprocess::decode_png(&fs::read(&a[4]).unwrap(), 16000000).unwrap();
    for pixel in rgb.chunks_exact_mut(3) {
        pixel.swap(0, 2)
    }
    let (regions, turns) = model
        .layout_v4_rgb_with_orientation(&rgb, w, h, 0.3, "auto", Some(path))
        .unwrap();
    println!("regions {}", regions.len());
    let g = Context::load(path).unwrap();
    let rect = [[0., 0.], [10., 0.], [10., 10.], [0., 10.]];
    let overlap = g
        .overlap(
            &rect,
            &[[5., 5.], [15., 5.], [15., 15.], [5., 15.]],
            "union",
        )
        .unwrap();
    let invalid = g
        .overlap(
            &rect,
            &[[0., 0.], [10., 10.], [0., 10.], [10., 0.]],
            "union",
        )
        .unwrap();
    fs::write(
        format!("{}.json", &a[4]),
        serde_json::json!({ "regions":regions,"turns":turns,"overlap":overlap,"invalid":invalid })
            .to_string(),
    )
    .unwrap()
}
