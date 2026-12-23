"""Record local build inputs and compare Windows SDK archive contents."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import zipfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def describe(path):
    return {"bytes": path.stat().st_size, "sha256": digest(path.read_bytes())}


def archive(path):
    if path.suffix == ".tgz":
        with tarfile.open(path, "r:gz") as package:
            files = {f.name: f.size for f in package if f.isfile()}
    else:
        with zipfile.ZipFile(path) as package:
            files = {
                f.filename: f.file_size for f in package.infolist() if not f.is_dir()
            }
    return {**describe(path), "unpacked": sum(files.values()), "files": files}


def git(*args):
    return subprocess.check_output(["git", *args])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", type=Path)
    parser.add_argument("--before", type=Path)
    args = parser.parse_args()
    stage = args.stage
    pack = json.loads(Path("bindings/wasm/target/release-pack.json").read_text())
    packages = {"browser": archive(Path(pack["archive"]))}
    for name, pattern in {
        "python": "wheel/*.whl",
        "node": "root/*.tgz",
        "node-native": "npm/*.tgz",
        "java": "java/rapid-doc-[0-9]*.jar",
        "jni": "java/rapid-doc-native-*.jar",
        "ort": "java/rapid-doc-ort-*.jar",
        "c-go": "native.zip",
    }.items():
        (path,) = stage.glob(pattern)
        packages[name] = archive(path)
    models = Path(os.environ["RAPID_MODELS_DIR"])
    paths = [
        "bindings",
        "rust",
        "Cargo.lock",
        "Cargo.toml",
        ".cargo",
        "scripts/release",
        "scripts/migration",
    ]
    changes = git("diff", "--binary", "HEAD", "--", *paths)
    other = git("ls-files", "-oz", "--exclude-standard", "--", *paths)
    inputs = {
        "commit": git("rev-parse", "HEAD").decode().strip(),
        "patch": digest(changes),
        "untracked": {
            os.fsdecode(p): describe(Path(os.fsdecode(p)))
            for p in other.split(b"\0")
            if p
        },
        "models": {
            p: describe(models / p)
            for p in (
                "pp_doclayoutv4.onnx",
                "PP-OCRv6_det_small.onnx",
                "PP-OCRv6_rec_small.onnx",
            )
        },
        "trees": {p: describe(stage / p) for p in ("tree.txt", "rust-tree.txt")},
        "packages": packages,
    }
    with (stage / "inventory.json").open("x", encoding="utf8") as f:
        json.dump(inputs, f, indent=2)
    before = json.loads(args.before.read_text()) if args.before else None
    growth = False
    for name, item in packages.items():
        print(name, item["bytes"], item["unpacked"])
        if before:
            old = before["packages"][name]
            for k in ("bytes", "unpacked"):
                delta = item[k] - old[k]
                print(" ", k, f"{delta:+d}")
                growth |= delta > 0
            for key in sorted(item["files"].keys() | old["files"].keys()):
                if item["files"].get(key) != old["files"].get(key):
                    print(" ", key, old["files"].get(key), "->", item["files"].get(key))
    if growth:
        raise SystemExit("Package growth requires review")


if __name__ == "__main__":
    main()
