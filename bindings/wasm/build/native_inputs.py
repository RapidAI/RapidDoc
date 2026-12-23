"""Compare native inputs and resolved features without running any publish action."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

web = Path(__file__).resolve().parents[1]
root = web.parents[1]
snapshot = web / "tests/native-inputs.json"
output = web / "target/native-inputs"


def command(*args):
    return subprocess.check_output(args, cwd=root, encoding="utf8").strip()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def collect():
    files = command(
        "git",
        "ls-files",
        "Cargo.*",
        ".cargo",
        ".github/workflows",
        "scripts/release",
        "bindings",
        "rust",
        "pyproject.toml",
        "setup.py",
        "MANIFEST.in",
        "rapid_doc/version.py",
    ).splitlines()
    files = [
        p
        for p in files
        if not p.startswith("bindings/wasm/")
        and (
            p.endswith(
                (
                    ".toml",
                    ".lock",
                    ".sha256",
                    ".yml",
                    ".xml",
                    "package.json",
                    "build.rs",
                    "version.py",
                    "setup.py",
                    "MANIFEST.in",
                )
            )
            or p.startswith("scripts/release/")
        )
    ]
    inputs = {
        p: digest((root / p).read_bytes().replace(b"\r\n", b"\n"))
        for p in sorted(files)
    }
    meta = json.loads(
        command("cargo", "metadata", "--locked", "--no-deps", "--format-version", "1")
    )
    members = sorted(p["name"] for p in meta["packages"])
    trees = {}
    output.mkdir(exist_ok=True, parents=True)
    for arch in ["x86_64", "aarch64"]:
        for os in ["pc-windows-msvc", "unknown-linux-gnu", "apple-darwin"]:
            target = f"{arch}-{os}"
            for mode in (
                ["cpu", "cuda"]
                if arch == "x86_64" and os != "apple-darwin"
                else ["cpu"]
            ):
                name = f"{target}-{mode}"
                extra = ["--features", "cuda"] if mode == "cuda" else []
                tree = command(
                    "cargo",
                    "tree",
                    "--locked",
                    "-p",
                    "rapiddoc",
                    "--target",
                    target,
                    "-e",
                    "features",
                    "--charset",
                    "ascii",
                    *extra,
                )
                tree = tree.replace(str(root), "<root>").replace("\\", "/")
                (output / f"{name}.txt").write_text(tree, encoding="utf8")
                trees[name] = digest(tree.encode())
    return {"members": members, "inputs": inputs, "features": trees}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--record", action="store_true", help="explicitly establish a reviewed baseline"
    )
    record = parser.parse_args().record
    current = collect()
    if record:
        current["commit"] = command("git", "rev-parse", "HEAD")
        current["tools"] = [
            command(tool, "--version") for tool in ("rustc", "cargo", "node", "python")
        ]
        snapshot.write_text(json.dumps(current, indent=2) + "\n", encoding="utf8")
    else:
        baseline = json.loads(snapshot.read_text(encoding="utf8"))
        for key, value in current.items():
            if value != baseline[key]:
                print(
                    "Changed",
                    key,
                    [
                        k
                        for k in set(value) | set(baseline[key])
                        if not isinstance(value, dict)
                        or value.get(k) != baseline[key].get(k)
                    ],
                )
                raise SystemExit(1)
    print(
        len(current["members"]),
        "members,",
        len(current["inputs"]),
        "inputs,",
        len(current["features"]),
        "trees",
    )
