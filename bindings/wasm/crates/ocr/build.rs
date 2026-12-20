fn main() {
    let source = "../../../../rust/rapiddoc-inference";
    let clipper = format!("{source}/vendor/clipper6");
    println!("cargo:rerun-if-changed={source}/src/seal_offset.cpp");
    println!("cargo:rerun-if-changed={clipper}");
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .warnings(false)
        .include(&clipper)
        .file(format!("{source}/src/seal_offset.cpp"))
        .file(format!("{clipper}/clipper.cpp"))
        .compile("rapiddoc_seal_clipper6");
}
