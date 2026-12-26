"""Build platform-default or CUDA artifacts on a clean SDK runner."""

import argparse
import json
import os
import shutil
import sys
import venv

from common import ROOT, OUT, check_version, run, sha, shared_library, ort_package_version
from native_platform import ort_backend
from runtime import stage


def go_environment():
    env = dict(os.environ)
    # cgo needs GCC on Windows Arm; Rust and GEOS must retain MSVC's compiler.
    if env.get("RAPIDDOC_GO_CC"):
        env["CC"] = env["RAPIDDOC_GO_CC"]
    return env


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--version", required=True)
    p.add_argument("--cuda", action="store_true")
    a = p.parse_args()
    check_version(a.version)
    if sys.platform == "darwin":
        # Use freetype-sys's bundled static build. Homebrew's FreeType links
        # machine-local dylibs and can require a newer macOS than our target.
        os.environ["FREETYPE2_NO_PKG_CONFIG"] = "1"
    if a.cuda and not os.environ.get("RAPIDDOC_OPERATOR_BUNDLE"):
        raise ValueError(
            "Set the platform CUDA_OPERATORS_* variable before requesting CUDA packaging"
        )
    platform, runtime, ort = stage(a.cuda)
    output = OUT / platform
    run("cargo", "fetch", "--locked")
    run(
        "cargo", "test", "--release", "--locked", "-p", "rapiddoc-inference",
        "--test", "sdk_geos", "--", "--include-ignored",
        env={**os.environ, "RAPIDDOC_SDK_GEOS_DIR": str(runtime / "geos")},
    )
    for script in [
        "generate_release_notice_policy.py",
        "sync_migration_notices.py",
        "compact_release_notices.py",
    ]:
        run(sys.executable, ROOT / "scripts/migration" / script)
    run(
        "cargo",
        "build",
        "--release",
        "--locked",
        "-p",
        "rapiddoc-python",
        "-p",
        "rapiddoc-java",
        "-p",
        "rapiddoc-c",
        "-p",
        "rapiddoc-node",
        "--features",
        (
            "pyo3/extension-module"
            if sys.platform == "darwin" or platform.endswith("-aarch64")
            else "rapiddoc-python/cuda,pyo3/extension-module"
        ),
    )
    migration = ROOT / "scripts/migration"
    native = output / "native"
    run(
        sys.executable,
        migration / "build_go_sdk.py",
        "--skip-build",
        "--ort-dir",
        ort,
        "--runtime-dir",
        runtime,
        "--output",
        native,
        *(["--cuda"] if a.cuda else []),
    )
    standalone = output / "node-standalone"
    run(
        sys.executable,
        migration / "build_node_sdk.py",
        "--skip-build",
        "--runtime-dir",
        native,
        "--output",
        standalone,
    )
    run(
        sys.executable,
        ROOT / "scripts/release/npm_packages.py",
        "--source",
        standalone,
        "--output",
        output / "npm",
    )
    run(
        sys.executable,
        migration / "build_java_sdk.py",
        "--ort-version",
        {"dml": "1.24.4", "webgpu": "1.32.0", None: "1.23.2"}[ort_backend(ort)],
        "--ort-package-version",
        ort_package_version(),
        "--skip-build",
        "--skip-tests",
        "--ort-dir",
        ort,
        "--runtime-dir",
        runtime,
        *(["--cuda"] if a.cuda else []),
    )
    mvn = shutil.which("mvn.cmd" if os.name == "nt" else "mvn")
    run(
        mvn,
        "-B",
        "-f",
        "bindings/java/pom.xml",
        "-Prelease",
        "-DskipTests",
        "-Drapid-doc.native.classifier=" + platform,
        "package",
    )
    java = output / "java"
    java.mkdir()
    for directory in [ROOT / "build/java-sdk", ROOT / "bindings/java/target"]:
        for f in directory.iterdir():
            if f.suffix in [".jar", ".pom"]:
                shutil.copy2(f, java / f.name)
    shutil.copy2(ROOT / "bindings/java/pom.xml", java / f"rapid-doc-{a.version}.pom")
    shutil.copy2(
        ROOT / "bindings/java/native/pom.xml",
        java / f"rapid-doc-native-{a.version}.pom",
    )
    raw = output / "wheel-raw"
    run(
        "maturin",
        "build",
        "--release",
        "--locked",
        "--manifest-path",
        "bindings/python/Cargo.toml",
        *([] if sys.platform == "darwin" or platform.endswith("-aarch64") else ["--features", "cuda"]),
        "--out",
        raw,
        *(
            ["--compatibility", "linux", "--auditwheel", "skip"]
            if sys.platform.startswith("linux")
            else []
        ),
    )
    wheels = output / "python"
    wheels.mkdir()
    for f in raw.glob("*.whl"):
        if os.name == "nt":
            shutil.copy2(f, wheels / f.name)
        elif sys.platform == "darwin":
            run(
                "delocate-wheel", "--require-archs",
                "arm64" if platform == "macos-aarch64" else "x86_64",
                "--wheel-dir", wheels, f,
            )
        else:
            run(
                "auditwheel",
                "repair",
                "--plat",
                "auto",
                "--exclude",
                "libcudart.so.12",
                "--exclude",
                "libcudnn.so.9",
                "--exclude",
                "libcublas.so.12",
                "--wheel-dir",
                wheels,
                f,
            )
    if a.cuda:
        from build_rapidformula_cuda import verify_bundle

        wheel, = wheels.glob("*.whl")
        verify_bundle(wheel, "rapid_doc_rust/runtime/onnx_ops/", os.name == "nt")
        verify_bundle(native.with_suffix(".zip"), "onnx_ops/", os.name == "nt")
    run(sys.executable, "-m", "twine", "check", *wheels.glob("*.whl"))
    run(
        "go",
        "test",
        "./...",
        cwd=ROOT / "bindings/go",
        env={**go_environment(), "RAPIDDOC_TEST_ROOT": ""},
    )
    run(
        mvn,
        "-B",
        "-f",
        "bindings/java/pom.xml",
        "-Dtest=InputOverloadsTest,NativeLoaderTest",
        "-Drapid-doc.native.classifier=" + platform,
        "test",
    )
    smoke(output, native, standalone, mvn)
    # The original node archive remains a convenient standalone download.
    shutil.copy2(
        native.with_suffix(".zip"),
        output / f"rapiddoc-native-{a.version}-{platform}.zip",
    )
    delivered = [
        p
        for directory in ["python", "npm", "java", "reports"]
        for p in (output / directory).iterdir()
        if p.is_file()
    ]
    delivered += list(output.glob("rapiddoc-native-*.zip"))
    (output / "checksums.json").write_text(
        json.dumps(
            {p.relative_to(output).as_posix(): sha(p) for p in delivered}, indent=2
        )
    )


def smoke(output, native, standalone, mvn):
    os.environ["RAPIDDOC_TEST_ROOT"] = str(ROOT)
    os.environ["RAPIDDOC_RUNTIME_DIR"] = str(native)
    # Hosted builds validate CPU execution even when packaging GPU libraries.
    # Actual CUDA inference belongs on the explicit GPU acceptance runner.
    os.environ["RAPID_DOC_DEVICE_MODE"] = "cpu"
    reports = output / "reports"
    reports.mkdir()
    consumer = output / "consumer"
    consumer.mkdir()
    venv.create(consumer / "python", with_pip=True)
    python = (
        consumer
        / "python"
        / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    )
    run(python, "-m", "pip", "install", *sorted((output / "python").glob("*.whl")))
    os.environ["RAPIDDOC_SMOKE_REPORT"] = str(reports / "python.json")
    run(python, "-I", ROOT / "scripts/release/smoke_python.py", cwd=consumer)
    run(python, "-I", ROOT / "bindings/python/tests/lifecycle_install.py", ROOT, cwd=consumer)
    # Verify the actual embedded dependencies, without the Python test override.
    for key in ("RAPIDDOC_RUNTIME_DIR", "RAPIDDOC_ONNXRUNTIME_LIBRARY",
                "RAPIDDOC_PDFIUM_LIBRARY", "RAPIDDOC_GEOS_LIBRARY", "RAPIDDOC_NODE_LIBRARY"):
        os.environ.pop(key, None)
    os.environ["RAPIDDOC_NATIVE_LIBRARY"] = str(
        native / shared_library("rapid_doc_c")
    )
    os.environ["RAPIDDOC_SMOKE_REPORT"] = str(reports / "go.json")
    run(
        "go", "run", ROOT / "scripts/release/smoke_go/main.go", cwd=ROOT / "bindings/go",
        env=go_environment(),
    )
    os.environ.pop("RAPIDDOC_NATIVE_LIBRARY", None)
    npm = "npm.cmd" if os.name == "nt" else "npm"
    node = consumer / "node"
    node.mkdir()
    run(
        npm,
        "install",
        "--ignore-scripts",
        "--no-audit",
        "--no-fund",
        *standalone.glob("*.tgz"),
        cwd=node,
    )
    shutil.copy2(ROOT / "scripts/release/smoke_node.cjs", node / "smoke.cjs")
    os.environ["RAPIDDOC_SMOKE_REPORT"] = str(reports / "node.json")
    run("node", "smoke.cjs", cwd=node)
    classpath_file = output / "classpath.txt"
    run(
        mvn,
        "-B",
        "-f",
        "bindings/java/pom.xml",
        "dependency:build-classpath",
        "-Drapid-doc.native.classifier=" + output.name,
        f"-Dmdep.outputFile={classpath_file}",
    )
    classpath = (
        str(ROOT / "bindings/java/target/classes")
        + os.pathsep
        + classpath_file.read_text().strip()
    )
    run(
        "javac",
        "--release",
        "8",
        "-cp",
        classpath,
        "-d",
        consumer,
        ROOT / "scripts/release/Smoke.java",
    )
    os.environ["RAPIDDOC_SMOKE_REPORT"] = str(reports / "java.json")
    run(
        "java",
        "-Xcheck:jni",
        "-cp",
        str(consumer) + os.pathsep + classpath,
        "io.github.rapidai.rapiddoc.Smoke",
    )
    expected = json.loads((reports / "python.json").read_text(encoding="utf8"))
    for language in ["go", "node", "java"]:
        if json.loads((reports / f"{language}.json").read_text(encoding="utf8")) != expected:
            raise ValueError(
                f"Same-platform seven-format binding output differs: {language}; see {reports}"
            )
    print("Seven-format installation and binding equivalence: PASS")


if __name__ == "__main__":
    main()
