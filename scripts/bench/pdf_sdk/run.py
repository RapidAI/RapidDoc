"""Windows x64. One cold parse per process, then warm repeats."""

import ctypes
from ctypes import wintypes as w
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent


class Counters(ctypes.Structure):
    # PROCESS_MEMORY_COUNTERS, including peak committed private memory.
    _fields_ = [
        ("size", w.DWORD),
        ("faults", w.DWORD),
        ("peak", ctypes.c_size_t),
        ("working_set_and_quotas", ctypes.c_size_t * 5),
        ("pagefile", ctypes.c_size_t),
        ("peak_pagefile", ctypes.c_size_t),
    ]


def measure(command, count, env):
    start = time.perf_counter()
    with subprocess.Popen(
        [*command, str(count)],
        env=env,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf8",
        errors="replace",
    ) as proc:
        rows = []
        for line in proc.stdout:
            if not line.startswith("PDF "):
                continue
            wall = time.perf_counter() - start
            _, ns, digest = line.split()
            rows.append(dict(ms=int(ns) / 1e6, sha256=digest, wall_ms=wall * 1000))
        if proc.wait() or len(rows) != count:
            raise RuntimeError(f"Invalid measurement for {command[0]}")
        # Popen on Windows keeps the process handle open until its object is freed.
        mem = Counters()
        if not ctypes.windll.psapi.GetProcessMemoryInfo(
            w.HANDLE(int(proc._handle)), ctypes.byref(mem), ctypes.sizeof(mem)
        ):
            raise ctypes.WinError()
        times = (ctypes.c_uint64 * 4)()
        if not ctypes.windll.kernel32.GetProcessTimes(
            w.HANDLE(int(proc._handle)), *(ctypes.byref(times, i * 8) for i in range(4))
        ):
            raise ctypes.WinError()
        return dict(
            rows=rows, peak_bytes=mem.peak, peak_commit_bytes=mem.peak_pagefile,
            cpu_ms=(times[2] + times[3]) / 10000,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", type=Path)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("output", type=Path)
    sdks = ["rust", "java", "node", "go", "python", "c"]
    parser.add_argument("--sdks", nargs="+", choices=sdks, default=sdks)
    parser.add_argument("--cold", type=int, default=5)
    parser.add_argument("--warm", type=int, default=10)
    args = parser.parse_args()
    if sys.platform != "win32" or args.cold < 1 or args.warm < 0:
        parser.error("Requires Windows, cold >= 1 and warm >= 0")
    if "java" in args.sdks and not os.environ.get("JAVA_HOME"):
        parser.error("Set JAVA_HOME to the JDK directory to bypass java.exe launchers")
    if not os.environ.get("RAPID_MODELS_DIR"):
        parser.error("Set RAPID_MODELS_DIR to the local models directory")
    stage = args.stage.resolve()
    if "python" in args.sdks and not list(
        (stage / "py/rapid_doc_rust").glob("_native*.pyd")
    ):
        parser.error("Unpack the local Python wheel into STAGE/py first")
    env = dict(
        os.environ,
        PYTHONPATH=str(stage / "py"),
        PDF_NODE_SDK=str(stage / "node"),
        RAPID_DOC_DEVICE_MODE="cpu",
        PYTHON_DOTENV_DISABLED="1",
        RAPIDDOC_NATIVE_LIBRARY=str(stage / "native/rapid_doc_c.dll"),
    )
    commands = {
        "rust": [stage / "rust.exe"],
        "python": [sys.executable, HERE / "python_sdk.py"],
        "c": [sys.executable, HERE / "c_abi.py"],
        "java": [
            Path(os.getenv("JAVA_HOME", "")) / "bin/java.exe",
            "-cp",
            os.pathsep.join(map(str, [stage / "java/*", stage / "classes"])),
            "Bench",
        ],
        "node": ["node", HERE / "node.cjs"],
        "go": [stage / "go.exe"],
    }
    sample = hashlib.sha256(args.pdf.read_bytes()).hexdigest()
    hashes = set()
    with args.output.open("x", encoding="utf8") as out:
        for sdk in args.sdks:
            for i in range(args.cold):
                run = measure(
                    [*commands[sdk], args.pdf.resolve()],
                    1 + (args.warm if i == 0 else 0),
                    env,
                )
                print(
                    json.dumps(dict(sdk=sdk, pdf=sample, **run)), file=out, flush=True
                )
                hashes.update(row["sha256"] for row in run["rows"])
                print(sdk, i, round(run["rows"][0]["wall_ms"]), flush=True)
    if len(hashes) != 1 or hashlib.sha256(b"").hexdigest() in hashes:
        raise RuntimeError("Markdown empty or inconsistent across runs or SDKs")


if __name__ == "__main__":
    main()
