"""Compile-only boundary checks. No native network or DLL execution."""

import shutil
from pathlib import Path

root = Path(__file__).resolve().parents[2]
out = root / "target/wasm-deps/adapt"
out.mkdir(parents=True, exist_ok=True)
shutil.copy(root / "Cargo.lock", out)
workspace = (root / "Cargo.toml").read_text(encoding="utf8")
(out / "Cargo.toml").write_text(
    '[workspace]\nmembers=["rapiddoc-pdf","rapiddoc-inference"]\n'
    + workspace[workspace.index("resolver =") :]
    .replace('"load-dynamic"', '"alternative-backend"')
    .replace('"api-23"', '"api-24"'),
    encoding="utf8",
)
for name in ("rapiddoc-pdf", "rapiddoc-inference"):
    dst = out / name
    shutil.copytree(root / "rust" / name, dst, dirs_exist_ok=True)
    manifest = dst / "Cargo.toml"
    text = manifest.read_text(encoding="utf8").replace(
        'path = "../', 'path = "../../../../rust/'
    )
    # No downloads in this compile-only check. Browser transport must use Fetch.
    text = text.replace(', features = ["rustls"]', "")
    manifest.write_text(text, encoding="utf8")

pdf = out / "rapiddoc-pdf/src"
lib = pdf / "lib.rs"
lib.write_text(
    lib.read_text(encoding="utf8").replace(
        "Pdfium::bind_to_library(&path)", "Pdfium::bind_to_system_library()"
    ),
    encoding="utf8",
)
for file, var, size in [
    ("image_infos.rs", "buffer", "bytes"),
    ("original_images.rs", "data", "size"),
]:
    path = pdf / file
    src = path.read_text(encoding="utf8")
    src = src.replace(
        "let ptr = api.FPDFBitmap_GetBuffer(bitmap.raw);",
        "let owned = api.FPDFBitmap_GetBuffer_as_vec(bitmap.raw);",
    )
    src = (
        src.replace("if ptr.is_null() {", f"if owned.len() < {size} {{", 1)
        if src.count("if ptr.is_null() {") == 1
        else src
    )
    src = src.replace(
        f"let {var} = std::slice::from_raw_parts(ptr.cast::<u8>(), {size});",
        f"let {var} = &owned[..{size}];",
    )
    path.write_text(src, encoding="utf8")

for name, arg in [("magika.rs", "path"), ("lib.rs", "runtime")]:
    path = out / "rapiddoc-inference/src" / name
    text = path.read_text(encoding="utf8")
    start = text.index(f"ort::init_from(&{arg})")
    end = text.index(".with_telemetry(false)", start)
    path.write_text(text[:start] + "ort::init()" + text[end:], encoding="utf8")
