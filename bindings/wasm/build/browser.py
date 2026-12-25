"""Build isolated, private browser artifacts. No publishing or native configuration."""

import json
import os
import shutil
import sys

from prepare import prepare
from tools import LOCK, TARGET, WEB, configure, run

EM = "wasm32-unknown-emscripten"
WEB_TARGET = "wasm32-unknown-unknown"
RELEASE = "--release" in sys.argv[1:]
PROFILE = "release" if RELEASE else "debug"
FLAGS = ["--release"] if RELEASE else []
DIST = TARGET / "release-site/dist" if RELEASE else WEB / "dist"


def build_pdf():
    dest = DIST / "pdf"
    dest.mkdir(exist_ok=True)
    run(
        "cargo",
        "build",
        "--locked",
        *FLAGS,
        "-p",
        "rapiddoc-web-pdf",
        "--target",
        WEB_TARGET,
    )
    run(
        "wasm-bindgen",
        "--target",
        "web",
        "--out-dir",
        dest,
        TARGET / WEB_TARGET / PROFILE / "rapiddoc_web_pdf.wasm",
    )
    for name in ("index.browser.js", "pdfium.wasm"):
        shutil.copyfile(WEB / "node_modules/@embedpdf/pdfium/dist" / name, dest / name)
    for name in ("pdf.mjs", "pages.mjs", "inspect.mjs"):
        shutil.copyfile(WEB / "src" / name, dest / name)


def build_web():
    run(
        "cargo",
        "build",
        "--locked",
        *FLAGS,
        "-p",
        "rapiddoc-web",
        "--target",
        WEB_TARGET,
    )
    run(
        "wasm-bindgen",
        "--target",
        "web",
        "--out-dir",
        DIST / "web",
        TARGET / WEB_TARGET / PROFILE / "rapiddoc_web.wasm",
    )


def build_modules(em, names):
    jpeg = TARGET / "jpeg"
    run(
        "cmake",
        "-S",
        TARGET / "turbojpeg-sys/libjpeg-turbo",
        "-B",
        jpeg,
        "-G",
        "Ninja",
        "-DCMAKE_TOOLCHAIN_FILE="
        + (em / "cmake/Modules/Platform/Emscripten.cmake").as_posix(),
        "-DCMAKE_MAKE_PROGRAM=" + shutil.which("ninja").replace(os.sep, "/"),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DENABLE_SHARED=OFF",
        "-DENABLE_STATIC=ON",
        "-DWITH_SIMD=OFF",
        "-DWITH_TURBOJPEG=ON",
        "-DCMAKE_C_FLAGS=-sSUPPORT_LONGJMP=wasm",
    )
    run("cmake", "--build", jpeg, "--target", "turbojpeg-static", "-j", "6")
    env = dict(
        os.environ,
        CXX_wasm32_unknown_emscripten="em++.exe",
        CC_wasm32_unknown_emscripten="emcc.exe",
        AR_wasm32_unknown_emscripten="emar.exe",
        CXXFLAGS_wasm32_unknown_emscripten="-fwasm-exceptions",
        CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_LINKER="emcc.exe",
        TURBOJPEG_SOURCE="explicit",
        TURBOJPEG_LIB_DIR=str(jpeg),
        TURBOJPEG_STATIC="1",
    )
    flags = [
        "-sDEFAULT_TO_CXX",
        "-sALLOW_MEMORY_GROWTH=1",
        "-sSTACK_SIZE=8388608",
        "-sMODULARIZE=1",
        "-sEXPORT_ES6=1",
        "-sENVIRONMENT=web,worker",
        "-sEXPORTED_RUNTIME_METHODS=HEAPU8",
    ]
    if RELEASE:
        flags.extend(["-O2", "-sASSERTIONS=0"])
    for name in names:
        symbols = (
            "_reserve,_prepare,_split,_decode,_length,_release"
            if name == "extras"
            else (
                "_reserve,_run_layout,_result_len,_release_page"
                if name == "layout"
                else (
                    "_rd_reserve,_rd_parse,_rd_length,_rd_release"
                    if name == "office"
                    else "_ocr_reserve,_ocr_step,_ocr_length,_ocr_release"
                )
            )
        )
        run(
            "cargo",
            "rustc",
            *FLAGS,
            "--locked",
            "-p",
            f"rapiddoc-web-{name}",
            "--bin",
            name,
            "--target",
            EM,
            "--",
            *["-Clink-arg=" + flag for flag in flags],
            "-Clink-arg=-sEXPORTED_FUNCTIONS=_main," + symbols,
            env=env,
        )
        for suffix in ("js", "wasm"):
            file = f"{name}.{suffix}"
            shutil.copyfile(TARGET / EM / PROFILE / file, DIST / file)
    if "extras" in names:
        shutil.copyfile(WEB / "src/extras-worker.mjs", DIST / "extras-worker.mjs")
    if set(names) & {"ocr", "layout", "extras"}:
        specs = {
            role: LOCK["models"][f"pp_ocrv6_{role}_small"] for role in ("det", "rec")
        }
        specs["layout"] = LOCK["models"]["pp_doclayoutv4"]
        for role, key in {
            "orientation": "rapid_orientation",
            "table": "lynxtsr_splitter",
            "table_head": "lynxtsr_head",
            "seal": "pp_ocrv4_mobile_seal_det",
            "formula": "rapid_formula_m",
            "formula_pdf": "rapid_formula_pdf",
        }.items():
            specs[role] = LOCK["models"][key]
        (DIST / "models.js").write_text(
            "export default " + json.dumps(specs) + ";\n", encoding="utf8"
        )
        ort = WEB / "node_modules/onnxruntime-web/dist"
        (DIST / "ort").mkdir(exist_ok=True)
        for file in (
            "ort.wasm.min.mjs",
            "ort-wasm-simd-threaded.mjs",
            "ort-wasm-simd-threaded.wasm",
        ):
            shutil.copyfile(ort / file, DIST / "ort" / file)


if __name__ == "__main__":
    em = configure()
    prepare()
    DIST.mkdir(exist_ok=True, parents=True)
    names = [a for a in sys.argv[1:] if a != "--release"] or [
        "web",
        "office",
        "ocr",
        "pdf",
        "layout",
        "extras",
    ]
    if "layout" in names:
        from geos import geos

        geos(em, RELEASE)
        shutil.copyfile(WEB / "src/layout-engine.mjs", DIST / "layout-engine.mjs")
    if "pdf" in names:
        build_pdf()
    if "web" in names:
        build_web()
    if modules := [
        name for name in names if name in ("office", "ocr", "layout", "extras")
    ]:
        build_modules(em, modules)
