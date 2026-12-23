"""Build the repository-pinned C ABI in the browser-only target tree."""

import hashlib
import shutil
from tools import TARGET, WEB, configure, run


def geos(em, release=False):
    archive = (
        WEB.parent / "python/python/rapid_doc_rust/runtime/geos/geos-3.13.1.tar.bz2"
    )
    if not archive.exists():
        archive = TARGET / "geos-3.13.1.tar.bz2"
    if (
        hashlib.sha256(archive.read_bytes()).hexdigest()
        != "df2c50503295f325e7c8d7b783aca8ba4773919cde984193850cf9e361dfd28c"
    ):
        raise ValueError("GEOS source mismatch")
    source = TARGET / "geos-3.13.1"
    if not source.is_dir():
        run("tar.exe", "-xf", archive, "-C", TARGET)
    build = TARGET / ("geos-release" if release else "geos")
    opt="-Os" if release else "-O0"
    run(
        "cmake",
        "-S",
        source,
        "-B",
        build,
        "-G",
        "Ninja",
        "-DCMAKE_TOOLCHAIN_FILE="
        + (em / "cmake/Modules/Platform/Emscripten.cmake").as_posix(),
        "-DCMAKE_MAKE_PROGRAM=" + shutil.which("ninja").replace("\\", "/"),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SHARED_LIBS=OFF",
        "-DBUILD_TESTING=OFF",
        f"-DCMAKE_CXX_FLAGS_RELEASE={opt} -DNDEBUG -include type_traits -include cstdint -include algorithm -include limits -include string -include stdexcept -include cmath -include cstdio -fwasm-exceptions",
    )
    run("cmake", "--build", build, "--target", "geos_c", "-j", "6")


if __name__ == "__main__":
    geos(configure())
