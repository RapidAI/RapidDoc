"""Prepare the two upstream archives in a fresh, isolated directory."""

import os
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import tomllib
from tools import ROOT, TARGET, TOOLS, WEB, check


def archive(name):
    item = TOOLS[name]
    version = item["version"]
    locked = tomllib.loads((ROOT / "Cargo.lock").read_text())["package"]
    pkg = next(x for x in locked if x["name"] == name and x["version"] == version)
    if pkg["checksum"] != item["sha256"]:
        raise ValueError(f"native lock mismatch: {name}")
    filename = f"{name}-{version}.crate"
    registry = Path(os.getenv("CARGO_HOME", Path.home() / ".cargo")) / "registry/cache"
    cached = next(registry.glob("index.crates.io-*/" + filename), TARGET / filename)
    if not cached.exists():
        with (
            urllib.request.urlopen(item["url"], timeout=120) as response,
            tempfile.NamedTemporaryFile(dir=TARGET, delete=False) as stream,
        ):
            shutil.copyfileobj(response, stream)
        partial = Path(stream.name)
        check(partial, item["sha256"])
        partial.replace(cached)
    check(cached, item["sha256"])
    return cached


def prepare():
    TARGET.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TARGET) as temp:
        for name in ("clipper-sys", "turbojpeg-sys"):
            with tarfile.open(archive(name)) as package:
                package.extractall(temp, filter="data")
            src = Path(temp) / f"{name}-{TOOLS[name]['version']}"
            if name == "clipper-sys":
                file = src / "build.rs"
                old = b'("windows", "msvc") =>'
                file.write_bytes(
                    file.read_bytes().replace(old, b'("emscripten", _) | ' + old)
                )
                check(file, TOOLS[name]["patched_sha256"])
                dest = WEB / "build/clipper-sys"
            else:
                dest = TARGET / name
            # Keep timestamps stable when inputs have not changed.
            for item in src.rglob("*"):
                if item.is_file():
                    path = dest / item.relative_to(src)
                    if path == WEB / "build/clipper-sys/Cargo.toml":
                        if item.read_bytes() != path.read_bytes().replace(
                            b"\r\n", b"\n"
                        ):
                            raise ValueError("clipper-sys manifest drift")
                        continue
                    if not path.exists() or item.read_bytes() != path.read_bytes():
                        path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(item, path)


if __name__ == "__main__":
    prepare()
