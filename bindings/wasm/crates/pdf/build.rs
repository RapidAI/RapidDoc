use std::{env, fs, path::Path};
fn main() {
    let root = Path::new("../../../../rust/rapiddoc-pdf/src");
    let dest = env::var("OUT_DIR").unwrap();
    let out = Path::new(&dest);
    println!("cargo:rerun-if-changed={}", root.display());
    let mut mods = String::new();
    for name in [
        "character_primitives",
        "classification",
        "image_infos",
        "parsed_document",
        "font_weight",
        "unicode_fallback",
        "legacy_vectors",
        "legacy_chars",
        "form_structure",
        "render",
    ] {
        let path = out.join(name).join("mod.rs");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        mods += &format!(
            "#[allow(dead_code,unused_imports)] #[path={:?}] mod {name};\n",
            path
        );
        copy(&root.join(format!("{name}.rs")), &path);
        if root.join(name).is_dir() {
            copy(&root.join(name), &out.join(name))
        }
    }
    fs::write(out.join("modules.rs"), mods).unwrap()
}
fn copy(src: &Path, dst: &Path) {
    if src.is_dir() {
        fs::create_dir_all(dst).unwrap();
        for f in fs::read_dir(src).unwrap() {
            let f = f.unwrap();
            copy(&f.path(), &dst.join(f.file_name()))
        }
        return;
    }
    let mut s = fs::read_to_string(src).unwrap().replace("\r\n", "\n");
    if src.ends_with("legacy_vectors.rs") {
        s = s[s.find("fn power2(").unwrap()..s.find("fn round3(").unwrap()].to_string();
    }
    if src.ends_with("form_structure.rs") {
        s = format!(
            "type M=[f64;6];\n{}",
            &s[s.find("pub(crate) fn multiply(").unwrap()..s.find("fn point(").unwrap()]
        );
    }
    if src.ends_with("image_infos.rs") {
        let a = s.find("let ptr = api.FPDFBitmap_GetBuffer(").unwrap();
        let b = s.find("let mut rgb = Vec::with_capacity(n * 3)").unwrap();
        s.replace_range(a..b,"let buffer=api.FPDFBitmap_GetBuffer_as_vec(bitmap.raw); if buffer.len()!=bytes {return Ok(None)}\n");
    }
    s = s
        .replace("std::time::Instant", "web_time::Instant")
        .replace("include_str!(\"unicode_fallback/", "include_str!(\"")
        .replace("libloading::Library", "crate::symbols::Library");
    fs::write(dst, s).unwrap()
}
