fn main() {
    adapt();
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
fn adapt() {
    use std::{env, fs, path::Path};
    let src = Path::new("../../../../rust/rapiddoc-inference/src");
    let out = env::var("OUT_DIR").unwrap();
    let read = |file: &str| {
        let path = src.join(file);
        println!("cargo:rerun-if-changed={}", path.display());
        fs::read_to_string(path).unwrap().replace("\r\n", "\n")
    };
    let seal = read("seal/mod.rs")
        .replace("mod crop;", "")
        .replace("pub use crop::Cropper;", "");
    let formula = read("formula/mod.rs");
    let latex_repair = read("formula/latex_repair.rs");
    let formula_head = formula
        [formula.find("use rapiddoc_core").unwrap()..formula.find("mod speckle;").unwrap()]
        .replace(
            "mod latex_repair;",
            &format!("mod latex_repair {{\n{latex_repair}\n}}\nuse latex_repair::fix_pp_formulanet_latex;"),
        );
    let pdf_formula_raw = read("formula/pdf_formula.rs");
    let pdf_formula = pdf_formula_raw
        .split_once("// --- ORT Model integration ---")
        .expect("pdf_formula ORT marker")
        .0;
    let orientation = read("lib.rs");
    let decoder = orientation
        .split_once("pub fn classify_orientation_png(")
        .unwrap()
        .1;
    let labels =
        &decoder[decoder.find("let labels =").unwrap()..decoder.find("let outputs =").unwrap()];
    let select = &decoder[decoder.find("if output.shape != vec![1, 4]").unwrap()
        ..decoder.find("/// 加载匹配哈希").unwrap()];
    let data = format!(
        "mod seal {{\n{seal}\n}}\nmod pdf_formula {{\n{pdf_formula}\n}}\nmod formula {{use crate::error;\n{formula_head}\n{}\n}}\nfn orientation_output(dictionary:&str,output:TensorOutput)->Result<Orientation,Error>{{{labels}\n{select}",
        &formula[formula.find("fn check_text(").unwrap()..formula.find("pub enum FormulaImage").unwrap()]
    );
    fs::write(Path::new(&out).join("adapted.rs"), data).unwrap()
}
