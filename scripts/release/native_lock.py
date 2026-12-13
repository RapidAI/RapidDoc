"""Pin the exact native ZIPs consumed by Go and Cargo for one SDK release."""
import argparse
import json
import zipfile
from pathlib import Path

from common import ROOT, sha

PLATFORMS = {
    f"{system}-{arch}" for system in ("windows", "linux", "macos")
    for arch in ("x86_64", "aarch64")
}
LOCKS = ("bindings/go/native.sha256", "rust/rapiddoc/build/native.sha256")


def check_pins(version):
    pins = [(ROOT / name).read_text(encoding="ascii") for name in LOCKS]
    if pins[0] != pins[1]:
        raise ValueError("Go and Cargo native hashes differ")
    names = {f"rapiddoc-native-{version}-{p}.zip" for p in PLATFORMS}
    for line in pins[0].splitlines():
        digest, _, name = line.partition("  ")
        if len(digest) != 64 or name not in names or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Use both native.sha256 files from the SDK native-lock artifact")
        names.remove(name)
    if names:
        raise ValueError(f"Missing SDK hashes: {names}")


def generate(directory, version):
    files = {}
    for archive in directory.rglob("rapiddoc-native-*.zip"):
        platform = archive.name.removeprefix(f"rapiddoc-native-{version}-").removesuffix(".zip")
        if platform.endswith("-cuda"):
            continue
        if platform not in PLATFORMS or platform in files:
            raise ValueError(f"Unexpected release archive: {archive}")
        with zipfile.ZipFile(archive) as z:
            manifest = json.loads(z.read("manifest.json"))
            if manifest["platform"] != platform or manifest["abi"] != 1:
                raise ValueError(f"Invalid native SDK manifest: {archive}")
        files[platform] = f"{sha(archive)}  {archive.name}\n"
    if set(files) != PLATFORMS:
        raise ValueError(f"Missing native packages: {PLATFORMS - set(files)}")
    return "".join(files[p] for p in sorted(files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("version")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    lock = generate(args.artifacts, args.version)
    for name in LOCKS:
        if args.output:
            target = args.output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(lock, encoding="ascii", newline="\n")
        elif (ROOT / name).read_text(encoding="ascii") != lock:
            raise SystemExit(f"{name} differs from the selected SDK build. Use its native-lock artifact.")
