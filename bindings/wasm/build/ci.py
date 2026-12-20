"""Prepare a clean Windows runner. No global SDK installation or publishing."""

import shutil
import urllib.request
import zipfile
from tools import TARGET, TOOLS, LOCK, check


def fetch(spec, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temp = path.with_suffix(".partial")
        with (
            urllib.request.urlopen(spec["url"], timeout=180) as r,
            temp.open("wb") as f,
        ):
            shutil.copyfileobj(r, f)
        check(temp, spec["sha256"])
        temp.replace(path)
    check(path, spec["sha256"])


def main():
    sdk = TARGET / "ci"
    archive = sdk / "emscripten.zip"
    fetch(TOOLS["emscripten"], archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(sdk)
    prefix = sdk / "install"
    config = {
        "LLVM_ROOT": str(prefix / "bin"),
        "BINARYEN_ROOT": str(prefix),
        "NODE_JS": [shutil.which("node.exe")],
    }
    (sdk / "emconfig").write_text(
        "".join(f"{key} = {value!r}\n" for key, value in config.items()),
        encoding="utf8",
    )
    fetch(
        {
            "url": "https://download.osgeo.org/geos/geos-3.13.1.tar.bz2",
            "sha256": "df2c50503295f325e7c8d7b783aca8ba4773919cde984193850cf9e361dfd28c",
        },
        TARGET / "geos-3.13.1.tar.bz2",
    )
    for spec in LOCK["models"].values():
        fetch(spec, TARGET / "models" / spec["filename"])


if __name__ == "__main__":
    main()
