"""Rebuild isolated Windows WASM dependency probes. Run from any directory."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[1]
out = root / "target/wasm-deps"
out.mkdir(exist_ok=True, parents=True)
os.chdir(root)
target = "wasm32-unknown-emscripten"
os.environ["CARGO_TARGET_DIR"] = str(out / "build")
local = out / "install/emscripten"
if (local / "emcc.exe").exists() and (out / "emconfig").exists():
    os.environ.update(EM_CONFIG=str(out / "emconfig"), EMSDK_PYTHON=sys.executable)
    os.environ["PATH"] = os.pathsep.join(
        [
            str(local),
            str(out / "tools/cmake/data/bin"),
            str(out / "tools/bin"),
            os.environ["PATH"],
        ]
    )
em = Path(shutil.which("emcc.exe") or "emcc.exe").resolve().parent
jpeg = out / "jpeg-wasm"
os.environ.update(
    CXX_wasm32_unknown_emscripten="em++.exe",
    CC_wasm32_unknown_emscripten="emcc.exe",
    AR_wasm32_unknown_emscripten="emar.exe",
    CXXFLAGS_wasm32_unknown_emscripten="-fwasm-exceptions",
    CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_LINKER="emcc.exe",
    CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUSTFLAGS="-C link-arg=-sALLOW_MEMORY_GROWTH=1 -C link-arg=-fexceptions -C link-arg=-sSTACK_SIZE=8388608",
    TURBOJPEG_SOURCE="explicit",
    TURBOJPEG_STATIC="1",
    TURBOJPEG_LIB_DIR=str(jpeg),
)


def run(*args):
    subprocess.run(args, check=True)


def workspace(name):
    dest = out / name
    (dest / "src").mkdir(parents=True, exist_ok=True)
    shutil.copy(here / f"{name}.toml", dest / "Cargo.toml")
    shutil.copy(root / "Cargo.lock", dest)
    return dest


def cmake(src, dest, lib, *flags):
    run(
        "cmake",
        "-S",
        src,
        "-B",
        dest,
        "-G",
        "Ninja",
        f"-DCMAKE_TOOLCHAIN_FILE={em.as_posix()}/cmake/Modules/Platform/Emscripten.cmake",
        "-DCMAKE_MAKE_PROGRAM=" + Path(shutil.which("ninja")).as_posix(),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SHARED_LIBS=OFF",
        *flags,
    )
    run("cmake", "--build", dest, "--target", lib, "-j", "6")


tasks = sys.argv[1:] or ["pure", "jpeg", "seal", "geos", "office", "adapt", "test"]
if "pure" in tasks:
    pure = workspace("pure")
    (pure / "src/lib.rs").touch()
    run(
        "cargo",
        "build",
        "--manifest-path",
        pure / "Cargo.toml",
        "--target",
        "wasm32-unknown-unknown",
    )
if {"jpeg", "office"}.intersection(tasks):
    meta = json.loads(
        subprocess.check_output(
            [
                "cargo",
                "metadata",
                "--format-version",
                "1",
                "--locked",
                "--filter-platform",
                "wasm32-unknown-unknown",
            ]
        )
    )
    crates = {p["name"]: Path(p["manifest_path"]).parent for p in meta["packages"]}
if "jpeg" in tasks:
    cmake(
        crates["turbojpeg-sys"] / "libjpeg-turbo",
        jpeg,
        "turbojpeg-static",
        "-DENABLE_SHARED=OFF",
        "-DENABLE_STATIC=ON",
        "-DWITH_SIMD=OFF",
        "-DWITH_TURBOJPEG=ON",
        "-DCMAKE_C_FLAGS=-sSUPPORT_LONGJMP=wasm",
    )
if "seal" in tasks:
    clip = Path("rust/rapiddoc-inference/vendor/clipper6")
    run(
        "em++.exe",
        "-std=c++17",
        "-fexceptions",
        "-I" + str(clip),
        clip / "clipper.cpp",
        "rust/rapiddoc-inference/src/seal_offset.cpp",
        here / "seal.cpp",
        "-o",
        out / "seal.js",
    )
if "geos" in tasks:
    src = out / "geos-3.13.1"
    build = out / "geos"
    run(
        "tar.exe",
        "-xf",
        "bindings/python/python/rapid_doc_rust/runtime/geos/geos-3.13.1.tar.bz2",
        "-C",
        out,
    )
    cmake(
        src,
        build,
        "geos_c",
        "-DBUILD_TESTING=OFF",
        "-DCMAKE_CXX_FLAGS_RELEASE=-O0 -DNDEBUG -include type_traits -include cstdint -include algorithm -include limits -include string -include stdexcept -include cmath -include cstdio -fwasm-exceptions",
    )
    run(
        "em++.exe",
        "-std=c++17",
        "-fwasm-exceptions",
        f"-I{build}/capi",
        f"-I{src}/include",
        f"-I{build}/include",
        here / "geos.cpp",
        build / "lib/libgeos_c.a",
        build / "lib/libgeos.a",
        "-o",
        out / "geometry.js",
    )
if "office" in tasks:
    office = workspace("office")
    shutil.copy(here / "office.rs", office / "src/main.rs")
    clip = office / "clipper-sys"
    shutil.copytree(crates["clipper-sys"], clip, dirs_exist_ok=True)
    script = clip / "build.rs"
    script.write_text(
        script.read_text(encoding="utf8").replace(
            '("windows", "msvc") =>', '("emscripten", _) | ("windows", "msvc") =>'
        ),
        encoding="utf8",
    )
    run(
        "cargo",
        "rustc",
        "--manifest-path",
        office / "Cargo.toml",
        "--target",
        target,
        "--",
        "-C",
        "link-arg=-sDEFAULT_TO_CXX",
    )
    run(
        em.parent / "bin/llvm-strip.exe",
        "--strip-debug",
        out / "build" / target / "debug/office.wasm",
    )
if "adapt" in tasks:
    run(sys.executable, here / "adapt.py")
    run(
        "cargo",
        "build",
        "--manifest-path",
        out / "adapt/Cargo.toml",
        "--target",
        target,
        "--keep-going",
    )
if "test" in tasks:
    run("node", here / "native.mjs")
