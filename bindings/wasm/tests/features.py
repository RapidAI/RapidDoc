"""Reject native runtime dependencies in browser builds and vice versa."""

import json
import subprocess
from pathlib import Path

web = Path(__file__).resolve().parents[1]


def tree(cwd, *args):
    return subprocess.check_output(
        ["cargo", "tree", "--locked", "-e", "features", "--prefix", "none", *args],
        cwd=cwd,
        text=True,
        encoding="utf8",
    )


for name in ("web", "office", "ocr", "pdf", "layout", "extras"):
    target = (
        "wasm32-unknown-unknown"
        if name in ("web", "pdf")
        else "wasm32-unknown-emscripten"
    )
    graph = tree(
        web,
        "-p",
        "rapiddoc-" + ("web" if name == "web" else "web-" + name),
        "--target",
        target,
    )
    for line in graph.splitlines():
        if line.split(" ")[0] in {
            "ort",
            "ort-sys",
            "libloading",
            "ureq",
            "rustls",
            "ort-web",
        }:
            raise SystemExit(line)
native = tree(web.parents[1], "-p", "rapiddoc-inference")
for feature in ("load-dynamic", "api-23"):
    assert f'ort feature "{feature}"' in native, feature
assert 'ort feature "alternative-backend"' not in native
pkg = json.loads((web / "package-lock.json").read_text())["packages"][
    "node_modules/onnxruntime-web"
]
assert (
    pkg["version"]
    == json.loads((web / "build/versions.json").read_text())["tools"][
        "onnxruntime-web"
    ]["version"]
)
print("Native ORT API 23 / browser ORT Web", pkg["version"])
