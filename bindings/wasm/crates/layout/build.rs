use std::{env, fs, path::Path};
fn main() {
    let base = Path::new("../../../../rust/rapiddoc-inference/src");
    let target = env::var("OUT_DIR").unwrap();
    let out = Path::new(&target);
    assembly(out);
    for f in ["layout/geos.rs", "layout/v4.rs", "runtime/named.rs"] {
        println!("cargo:rerun-if-changed={}", base.join(f).display())
    }
    let read = |name: &str| {
        fs::read_to_string(base.join(name))
            .unwrap()
            .replace("\r\n", "\n")
    };
    // Replace only the native shared-library loader with the same C ABI.
    let mut g = read("layout/geos.rs")
        .replace("//!", "//")
        .replace("use libloading::Library;", "")
        .replace("    _libraries: Vec<Library>,", "")
        .replace("_libraries: libraries,", "");
    let mut bindings = String::from("extern \"C\" {\n");
    let mut init = String::new();
    for (field, symbol, kind) in [
        ("init", "GEOS_init_r", "Init"),
        ("finish", "GEOS_finish_r", "Finish"),
        ("create", "GEOSCoordSeq_create_r", "Create"),
        ("set_x", "GEOSCoordSeq_setX_r", "Set"),
        ("set_y", "GEOSCoordSeq_setY_r", "Set"),
        ("ring", "GEOSGeom_createLinearRing_r", "Ring"),
        ("polygon", "GEOSGeom_createPolygon_r", "Polygon"),
        ("destroy", "GEOSGeom_destroy_r", "Destroy"),
        ("destroy_seq", "GEOSCoordSeq_destroy_r", "Destroy"),
        ("valid", "GEOSisValid_r", "Valid"),
        ("buffer", "GEOSBuffer_r", "Buffer"),
        ("make_valid", "GEOSMakeValid_r", "MakeValid"),
        ("intersection", "GEOSIntersection_r", "Binary"),
        ("union", "GEOSUnion_r", "Binary"),
        ("area", "GEOSArea_r", "Area"),
    ] {
        assert!(g.contains(symbol));
        let sig = g
            .split_once(&format!("type {kind} = unsafe extern \"C\" fn("))
            .unwrap()
            .1
            .split_once(';')
            .unwrap()
            .0;
        let (args, ret) = sig.split_once(')').unwrap();
        let args = args
            .split(", ")
            .filter(|s| !s.is_empty())
            .map(|s| format!("_: {s}"))
            .collect::<Vec<_>>()
            .join(",");
        bindings += &format!("fn {symbol}({args}){ret};\n");
        init += &format!("let {field}:{kind}={symbol};\n");
    }
    bindings += "}\n";
    init += "let make_valid=Some(make_valid);\n";
    g.replace_range(
        g.find("unsafe fn load_library").unwrap()..g.find("pub struct Context").unwrap(),
        &bindings,
    );
    g.replace_range(
        g.find("let mut libraries").unwrap()..g.find("let context = init()").unwrap(),
        &init,
    );
    fs::write(out.join("geos.rs"), g).unwrap();
    // Exclude the native ORT provider comparison hook. Decode stays unchanged.
    let mut v = read("layout/v4.rs");
    v.replace_range(
        v.find("pub(crate) struct Check").unwrap()..v.find("pub(crate) fn decode").unwrap(),
        "",
    );
    fs::write(out.join("v4.rs"), v).unwrap();
    let n = read("runtime/named.rs");
    let start = n.find("pub(crate) enum OutputRef").unwrap();
    fs::write(
        out.join("named.rs"),
        &n[start..start + n[start..].find("\n}").unwrap() + 2],
    )
    .unwrap();
    println!(
        "cargo:rustc-link-search=native={}",
        Path::new(if env::var("PROFILE").unwrap()=="release" {"../../target/geos-release/lib"}else{"../../target/geos/lib"})
            .canonicalize()
            .unwrap()
            .display()
    );
    println!("cargo:rustc-link-lib=static=geos_c");
    println!("cargo:rustc-link-lib=static=geos");
}
// Generate imports for the native pure page assembly path. Keep the native
// module tree in place; only select the dependency-free parts of large files.
fn assembly(out: &Path) {
    let src = Path::new("../../../../rust/rapiddoc/src")
        .canonicalize()
        .unwrap();
    let read = |name: &str| {
        let file = src.join(name);
        println!("cargo:rerun-if-changed={}", file.display());
        fs::read_to_string(file).unwrap().replace("\r\n", "\n")
    };
    let part = |name: &str, a: &str, b: &str| {
        let data = read(name);
        let s = data.find(a).unwrap();
        let e = data[s..].find(b).unwrap();
        data[s..s + e].to_owned()
    };
    let mut source = part("lib.rs", "macro_rules! cached_regex", "#[cfg(test)]");
    for (name, file) in [
        ("legacy_page", "page_assembly/mod.rs"),
        ("legacy_block_sort", "legacy_block_sort.rs"),
        ("legacy_paragraphs", "legacy_paragraphs.rs"),
    ] {
        source += &format!(
            "#[allow(dead_code,unused_imports)] #[path={:?}] mod {name};\n",
            src.join(file)
        )
    }
    source += &format!("#[path={:?}] mod recovery_text;", src.join("recovery_text.rs"));
    source+="#[allow(dead_code)] mod processing{use crate::legacy_page::{invalid,limit,unsupported,validate_tree};use rapiddoc_core::Error;use serde_json::{Value,json};";
    source += &format!(
        "#[path={:?}] pub mod metrics;",
        src.join("processing/metrics.rs")
    );
    source += &part(
        "processing/mod.rs",
        "const IGNORED:",
        "#[path = \"table/tiled_tables",
    )
    .replace("rapiddoc_inference::layout_geos", "crate::layout_geos");
    // Share native PDF span grouping and formula masking without native detector bindings.
    source += "pub mod formula_crops {use super::rect;use crate::legacy_page::assets::Pixels;use rapiddoc_core::Error;use serde_json::Value;";
    source += &part("processing/ocr/crops.rs", "fn int_rect(", "/// 仅规划/导出区域；模型推理执行器必须继续按旧公式→OCR→表格→后处理顺序执行。")
        .replace("fn expand(", "pub(crate) fn expand(");
    source += "}";
    source += "pub mod native_ocr {";
    source += &read("processing/ocr/native_ocr/mod.rs").replace("pub mod detection;", "");
    source += "}";
    source += "pub mod inline_output{use std::sync::OnceLock;use serde_json::{json,Value};";
    let inline = "processing/document/inline_output/";
    source += &part(&(inline.to_owned() + "mod.rs"), "fn config()", "fn blank(");
    fs::copy(
        src.join(inline).join("config.json"),
        out.join("config.json"),
    )
    .unwrap();
    source += &part(
        &(inline.to_owned() + "spans.rs"),
        "pub(super) fn unescape(",
        "fn append(",
    )
    .replace("pub(super) fn unescape(", "pub(crate) fn unescape_html(");
    source += "}}";
    fs::write(out.join("assembly.rs"), source).unwrap();
}
