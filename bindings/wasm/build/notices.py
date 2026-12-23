"""Collect notices for the browser package only, without build host paths."""

import json
import re
from packaging.licenses import canonicalize_license_expression as spdx
import subprocess
from pathlib import Path
from tools import WEB, ROOT, TARGET, TOOLS


def cargo(*args):
    return subprocess.check_output(
        ["cargo", *args, "--locked", "--offline"], cwd=WEB, text=True, encoding="utf8"
    )


parts = {}
licenses = {}


def add(label, path):
    data = path.read_text(encoding="utf8", errors="replace").strip()
    if not data:
        raise ValueError(path)
    parts.setdefault(data, set()).add(label)


for target, names in [
    ("wasm32-unknown-unknown", ["web", "web-pdf"]),
    (
        "wasm32-unknown-emscripten",
        ["web-ocr", "web-office", "web-layout", "web-extras"],
    ),
]:
    tree = cargo(
        "tree",
        "--target",
        target,
        "--prefix",
        "none",
        "--edges",
        "normal",
        "--format",
        "{p}",
        *[arg for name in names for arg in ("-p", "rapiddoc-" + name)],
    )
    selected = {tuple(line.split()[:2]) for line in tree.splitlines() if line.strip()}
    metadata = json.loads(
        cargo("metadata", "--format-version", "1", "--filter-platform", target)
    )
    for pkg in metadata["packages"]:
        key = (pkg["name"], "v" + pkg["version"])
        if key not in selected:
            continue
        selected.discard(key)
        label = " ".join(key)
        if not pkg["license"]:
            raise ValueError("Unclassified " + label)
        licenses[label] = spdx(re.sub(r"\s*/\s*", " OR ", pkg["license"]))
        folder = Path(pkg["manifest_path"]).parent
        for f in sorted(folder.iterdir()):
            if f.is_file() and f.name.upper().startswith(
                ("LICENSE", "LICENCE", "COPYING", "NOTICE")
            ):
                add(label, f)
    if selected:
        raise ValueError(selected)

for name in ["onnxruntime-web", "@embedpdf/pdfium"]:
    folder = WEB / "node_modules" / name
    spec = json.loads((folder / "package.json").read_text())
    assert (
        spec["version"] == TOOLS[name]["version"]
        and spec["license"] == TOOLS[name]["license"]
    )
    licenses[name + " " + spec["version"]] = spec["license"]
add("ONNX Runtime", ROOT / "native/onnx_ops/third_party/onnxruntime/LICENSE")
add("@embedpdf/pdfium", folder / "LICENSE")
add("PDFium", folder / "LICENSE.pdfium")
licenses["PDFium"] = "BSD-3-Clause"
licenses["GEOS 3.13.1"] = "LGPL-2.1-or-later"
add("GEOS 3.13.1 (static WASM link)", TARGET / "geos-3.13.1/COPYING")
for directory in [
    "licenses",
    "rust/rapiddoc-office/licenses",
    "rust/rapiddoc-pdf/licenses",
    "rust/rapiddoc-inference/licenses",
]:
    for f in sorted((ROOT / directory).glob("*.txt")):
        add(f.relative_to(ROOT).as_posix(), f)
licenses["LynxTSR"] = "Apache-2.0"
for name in ("LICENSE", "NOTICE"):
    add("LynxTSR", ROOT / "rust/rapiddoc-inference/src/table/lynxtsr" / name)
licenses = {key: spdx(value) for key, value in licenses.items()}
(WEB / "components.json").write_text(
    json.dumps(licenses, indent=2, sort_keys=True) + "\n", encoding="utf8", newline="\n"
)
(WEB / "THIRD_PARTY_NOTICES.txt").write_text(
    "RapidDoc browser development package. No model weights included.\nGEOS 3.13.1 is statically linked in layout.wasm. See build/geos.py in source for rebuild instructions.\n"
    + "".join(
        "\n==== " + ", ".join(sorted(labels)) + " ====\n" + body + "\n"
        for body, labels in sorted(parts.items())
    ),
    encoding="utf8",
    newline="\n",
)
print(len(licenses), "components,", len(parts), "notice texts")
