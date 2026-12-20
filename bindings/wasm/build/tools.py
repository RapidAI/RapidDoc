"""Pinned Windows x64 build environment. Keep all overrides in this process."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]
ROOT = WEB.parents[1]
TARGET = WEB / "target"
LOCK = json.loads((WEB / "build/versions.json").read_text())
TOOLS = LOCK["tools"]


def check(path, sha):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
            raise ValueError(f"checksum mismatch: {path}")


def run(*args, **kwargs):
    subprocess.run(args, cwd=WEB, check=True, **kwargs)


def configure():
    os.environ["CARGO_TARGET_DIR"] = str(TARGET)
    # An optional local SDK cache. CI can supply an activated SDK instead.
    cache = Path(os.environ.get("RAPIDDOC_WASM_TOOLS", ROOT / "target/wasm-deps"))
    if (cache / "emconfig").is_file():
        os.environ["EM_CONFIG"] = str(cache / "emconfig")
        os.environ["PATH"] = os.pathsep.join(
            [
                str(cache / p)
                for p in ("install/emscripten", "tools/cmake/data/bin", "tools/bin")
            ]
            + [os.environ["PATH"]]
        )
    cli = TARGET / "tools/wasm-bindgen.exe"
    if cli.is_file():
        os.environ["PATH"] = str(cli.parent) + os.pathsep + os.environ["PATH"]
    for name, exe in [
        ("rustc", "rustc"),
        ("emscripten", "emcc"),
        ("cmake", "cmake"),
        ("ninja", "ninja"),
        ("wasm-bindgen", "wasm-bindgen"),
    ]:
        path = shutil.which(exe + ".exe")
        if not path:
            raise RuntimeError(f"missing {exe}.exe")
        if "exe_sha256" in TOOLS[name]:
            check(Path(path), TOOLS[name]["exe_sha256"])
        if name in ("cmake", "ninja", "rustc"):
            tool = (
                Path(
                    subprocess.check_output(
                        ["rustup", "which", "rustc"], text=True
                    ).strip()
                )
                if name == "rustc"
                else Path(path)
            )
            check(tool, TOOLS[name]["sha256"])
        version = subprocess.check_output([path, "--version"], text=True).splitlines()[
            0
        ]
        if TOOLS[name]["version"] not in version:
            raise RuntimeError(f"unexpected {name}: {version}")
        if name == "emscripten":
            em = Path(path).parent
    for name in ("onnxruntime-web", "@embedpdf/pdfium"):
        check(WEB / "node_modules" / name / TOOLS[name]["asset"], TOOLS[name]["sha256"])
    models = json.loads((ROOT / "rust/rapiddoc-inference/models.json").read_text())[
        "models"
    ]
    for key, value in LOCK["models"].items():
        if models[key] != value:
            raise ValueError(f"Model drift: {key}")
    return em


if __name__ == "__main__":
    print("Verified tools", configure())
