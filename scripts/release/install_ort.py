"""Stage an isolated native ORT runtime for the Rust, Java, Go and Node SDKs."""

import argparse
import platform
import subprocess
import sys
import tempfile
from pathlib import Path


PACKAGES = {
    "directml": ["onnxruntime-directml==1.24.4"],
    "webgpu": ["onnxruntime==1.32.0", "onnxruntime-ep-webgpu==0.6.0"],
}


def select_backend(request, system, machine):
    arch = machine.lower()
    x64 = arch in ("amd64", "x86_64")
    arm = arch in ("aarch64", "arm64")
    if request == "auto":
        request = "directml" if system == "win32" and x64 else "webgpu"
    if request == "directml" and system == "win32" and x64:
        return request
    if request == "webgpu" and (
        (system in ("win32", "linux") and (arm or x64)) or (system == "darwin" and arm)
    ):
        return request
    raise ValueError(f"No configured {request} package for {system}/{machine}")


def verify(root, backend, system):
    capi = root / "onnxruntime" / "capi"
    core, plugin = {
        "win32": ("onnxruntime.dll", "onnxruntime_providers_webgpu.dll"),
        "linux": ("libonnxruntime.so*", "libonnxruntime_providers_webgpu.so"),
        "darwin": ("libonnxruntime.*.dylib", "libonnxruntime_providers_webgpu.dylib"),
    }[system]
    if not any(p.is_file() for p in capi.glob(core)):
        raise ValueError(f"Missing {core} in {capi}")
    provider = (
        capi / "DirectML.dll" if backend == "directml"
        else root / "onnxruntime_ep_webgpu" / plugin
    )
    if not provider.is_file():
        raise ValueError(f"Missing provider library {provider}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["auto", *PACKAGES])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wheel-dir", type=Path, help="Install from local wheels only")
    args = parser.parse_args()
    output = args.output.absolute()
    if output.exists() or output.is_symlink():
        parser.error(f"Choose a new directory, already exists: {output}")
    try:
        backend = select_backend(args.backend, sys.platform, platform.machine())
    except ValueError as exc:
        parser.error(str(exc))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "runtime"
        command = [
            sys.executable, "-m", "pip", "install", "--only-binary=:all:",
            "--no-deps", "--no-compile", "--target", str(stage),
        ]
        if args.wheel_dir:
            command.extend(["--no-index", "--find-links", str(args.wheel_dir)])
        subprocess.run(command + PACKAGES[backend], check=True)
        verify(stage, backend, sys.platform)
        stage.rename(output)
    print(f"{backend} ready. RAPIDDOC_RUNTIME_DIR={output}")


if __name__ == "__main__":
    main()
