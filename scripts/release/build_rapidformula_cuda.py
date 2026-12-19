"""Build the shared RapidFormula-M decoder into a CUDA distribution."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]


def verify_bundle(archive, prefix, windows):
    """Check final artifacts after wheel repair or SDK packaging."""
    decoder = "rapidformula_cuda.dll" if windows else "librapidformula_cuda.so"
    operators = "onnxruntime_ops.dll" if windows else "libonnxruntime_ops.so"
    with ZipFile(archive) as package:
        for name in (decoder, operators):
            if not package.getinfo(prefix + name).file_size:
                raise ValueError(f"{archive}: empty {name}")
        data = package.read(prefix + decoder)
        if not data.startswith(b"MZ" if windows else b"\x7fELF"):
            raise ValueError(f"{archive}: wrong platform for {decoder}")
        for entry in ("create", "step", "batch", "destroy"):
            symbol = f"rapidformula_cuda_{entry}_v1"
            if symbol.encode() + b"\0" not in data:
                raise ValueError(f"{archive}: missing {symbol}")


def build(directory):
    windows = sys.platform == "win32"
    output = directory.resolve() / ("rapidformula_cuda.dll" if windows else "librapidformula_cuda.so")
    source = ROOT / "rust/rapiddoc-inference/native/rapidformula_cuda.cu"
    nvcc = os.getenv("NVCC") or shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("CUDA 12 nvcc is required to build the CUDA distribution")
    flags = ["-O3", "--shared", "-std=c++17", "--cudart", "shared"]
    if os.getenv("CXX"):
        flags += ["-ccbin", os.environ["CXX"]]
    flags += ["-Xcompiler=/EHsc" if windows else "-Xcompiler=-fPIC"]
    for arch in (75, 80, 86, 89, 90):
        flags += ["-gencode", f"arch=compute_{arch},code=sm_{arch}"]
    flags += ["-gencode", "arch=compute_90,code=compute_90"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([nvcc, *flags, str(source), "-lcublas", "-o", output], cwd=tmp, check=True)
    print(output)


if __name__ == "__main__":
    build(ROOT / "rapid_doc/backend/onnx_ops/lib")
