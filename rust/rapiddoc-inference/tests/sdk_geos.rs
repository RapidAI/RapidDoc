//! Run from scripts/release/build.py against the staged SDK, before packaging.
use rapiddoc_inference::layout_geos::Context;
use std::{env, fs, path::PathBuf};

#[test]
#[ignore = "SDK packaging: requires the staged GEOS distribution"]
fn packaged_geometry_runtime_with_source_archive() {
    let root = PathBuf::from(env::var_os("RAPIDDOC_SDK_GEOS_DIR").expect("staged GEOS directory"));
    let archive = root.join("geos-3.13.1.tar.bz2");
    assert!(fs::metadata(&archive).expect("GEOS source archive").len() > 0);
    let library = fs::read_dir(&root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| {
            let name = path.file_name().unwrap().to_string_lossy();
            if cfg!(windows) {
                name.starts_with("geos_c") && name.ends_with(".dll")
            } else if cfg!(target_os = "macos") {
                name.starts_with("libgeos_c") && name.ends_with(".dylib")
            } else {
                name.starts_with("libgeos_c") && name.contains(".so")
            }
        })
        .expect("staged GEOS C library");
    let context = Context::load(&library).unwrap();
    let square = [[0., 0.], [10., 0.], [10., 10.], [0., 10.]];
    assert_eq!(context.overlap(&square, &square, "union").unwrap(), 1.);
}
