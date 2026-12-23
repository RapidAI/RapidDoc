"""Install only the locked CLI into the local build directory."""

import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

from tools import TARGET, TOOLS, check

tool = TOOLS["wasm-bindgen"]
dest = TARGET / "tools"
dest.mkdir(parents=True, exist_ok=True)
archive = Path(sys.argv[1]) if len(sys.argv) > 1 else dest / "bindgen.tar.gz"
if len(sys.argv) == 1:
    with (
        urllib.request.urlopen(tool["url"], timeout=120) as response,
        archive.open("wb") as stream,
    ):
        shutil.copyfileobj(response, stream)
check(archive, tool["sha256"])
with tarfile.open(archive) as package:
    member = next(
        m for m in package if m.isfile() and m.name.endswith("/wasm-bindgen.exe")
    )
    with (
        package.extractfile(member) as data,
        (dest / "wasm-bindgen.exe").open("wb") as exe,
    ):
        shutil.copyfileobj(data, exe)
check(dest / "wasm-bindgen.exe", tool["exe_sha256"])
