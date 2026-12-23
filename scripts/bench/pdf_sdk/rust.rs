use rapiddoc::{ParseOptions, RapidDoc, RapidDocConfig, RuntimeResources};
use sha2::{Digest, Sha256};
use std::{env, path::PathBuf, time::Instant};

fn main() {
    let mut args = env::args_os().skip(1);
    let path = PathBuf::from(args.next().unwrap());
    let n: usize = args.next().unwrap().to_str().unwrap().parse().unwrap();
    let mut config = RapidDocConfig {
        device: "cpu".into(),
        formula_enable: false,
        table_enable: false,
        ..Default::default()
    };
    config.layout_config["docvortex_mode"] = "off".into();
    let library = PathBuf::from(env::var_os("RAPIDDOC_NATIVE_LIBRARY").unwrap());
    let resources = RuntimeResources {
        bundle_dirs: vec![library.parent().unwrap().to_owned()],
        model_directory: env::var_os("RAPID_MODELS_DIR").map(PathBuf::from),
        allow_download: false,
        ..Default::default()
    };
    let engine = RapidDoc::new(config, resources);
    for _ in 0..n {
        let start = Instant::now();
        let doc = engine.parse(&path, &ParseOptions::default()).unwrap();
        let elapsed = start.elapsed().as_nanos();
        let digest = Sha256::digest(doc.markdown.as_str().unwrap().as_bytes());
        println!("PDF {elapsed} {digest:x}");
    }
}
