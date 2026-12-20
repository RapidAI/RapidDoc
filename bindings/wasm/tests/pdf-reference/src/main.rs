use rapiddoc_pdf::{character_primitives, image_infos, classification};
use rapiddoc_core::Limits;
use serde_json::json;
use std::{path::Path, env, fs};
fn main() {
    let args: Vec<_> = env::args().collect();
    let p = Path::new(&args[1]);
    let limits = Limits::pdf_host();
    for f in &args[2..] {
        let data = fs::read(f).unwrap();
        let chars =
            character_primitives::read_visible_geometry(p, &data, 0, None, true, &limits).unwrap();
        let images = image_infos::read(p, &data, 0, None, &limits).unwrap();
        let method = classification::classify(p, &data, 0, None);
        println!("{f} {}", method["method"]);
        fs::write(
            format!("{f}.json"),
            json!({"chars":chars,"images":images,"method":method["method"]}).to_string(),
        )
        .unwrap();
    }
}
