"""Regression checks for ORT archives whose aliases must not become extra binaries."""

import hashlib
import json
import io
from pathlib import Path
import sys
import tarfile
from urllib.error import HTTPError
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/release"))
import runtime
import install_ort
import native_lock
from native_platform import ort_library_files


def test_native_lock_matches_build_for_go_and_rust(tmp_path, monkeypatch):
    monkeypatch.setattr(native_lock, "ROOT", tmp_path)
    for platform in native_lock.PLATFORMS:
        archive = tmp_path / f"rapiddoc-native-1.2.3-{platform}.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("manifest.json", json.dumps({"platform": platform, "abi": 1}))
    pins = native_lock.generate(tmp_path, "1.2.3")
    for name in native_lock.LOCKS:
        path = tmp_path / name
        path.parent.mkdir(parents=True)
        path.write_text(pins)
    native_lock.check_pins("1.2.3")
    with pytest.raises(ValueError):
        native_lock.check_pins("1.2.4")
    archive.unlink()
    with pytest.raises(ValueError, match="Missing native packages"):
        native_lock.generate(tmp_path, "1.2.3")


def test_native_wheel_payload_and_plugin_notices(tmp_path, monkeypatch):
    packages = json.loads(Path(runtime.__file__).with_name("ort-wheels.json").read_text())
    assert set(packages) == native_lock.PLATFORMS - {"macos-x86_64"}

    def download(url, dest, digest):
        assert len(digest) == 64 and url.startswith("https://files.pythonhosted.org/")
        with zipfile.ZipFile(dest, "w") as z:
            if "onnxruntime_ep_webgpu" in url:
                z.writestr("onnxruntime_ep_webgpu/libonnxruntime_providers_webgpu.so", b"plugin")
                base = "plugin.dist-info/licenses/"
            else:
                z.writestr("onnxruntime/capi/libonnxruntime.so.1.32.0", b"core")
                z.writestr("onnxruntime/capi/onnxruntime_pybind11_state.so", b"unused")
                base = "onnxruntime/"
            for name in ("LICENSE", "ThirdPartyNotices.txt"):
                z.writestr(base + name, b"notice")

    monkeypatch.setattr(runtime, "download", download)
    dest = tmp_path / "ort"
    runtime.stage_accelerated_ort("linux-x86_64", dest, tmp_path)
    from native_platform import ort_backend, ort_notices
    assert ort_backend(dest) == "webgpu"
    assert len(ort_notices(dest)) == 4
    assert not list(dest.glob("*pybind*"))


@pytest.mark.parametrize("system,arch,expected", [
    ("win32", "AMD64", "directml"), ("win32", "ARM64", "webgpu"),
    ("linux", "x86_64", "webgpu"), ("linux", "aarch64", "webgpu"),
    ("darwin", "arm64", "webgpu"),
])
def test_sdk_provider_selection(system, arch, expected):
    assert install_ort.select_backend("auto", system, arch) == expected


def test_sdk_unsupported_provider_fails_before_install():
    with pytest.raises(ValueError):
        install_ort.select_backend("directml", "linux", "x86_64")


def test_sdk_install_preserves_existing_directory(tmp_path, monkeypatch):
    existing = tmp_path / "onnxruntime.dll"
    existing.write_bytes(b"existing")
    monkeypatch.setattr(sys, "argv", ["install_ort.py", "auto", "--output", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        install_ort.main()
    assert exc.value.code == 2
    assert existing.read_bytes() == b"existing"


def test_sdk_install_rejects_incomplete_webgpu(tmp_path, monkeypatch):
    output = tmp_path / "sdk"
    monkeypatch.setattr(install_ort.sys, "platform", "linux")
    monkeypatch.setattr(install_ort.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(sys, "argv", [
        "install_ort.py", "auto", "--output", str(output), "--wheel-dir", str(tmp_path)
    ])

    def fake_install(command, check):
        assert check and "--no-index" in command and "--no-deps" in command
        root = Path(command[command.index("--target") + 1])
        capi = root / "onnxruntime/capi"
        capi.mkdir(parents=True)
        (capi / "libonnxruntime.so.1.32.0").touch()

    monkeypatch.setattr(install_ort.subprocess, "run", fake_install)
    with pytest.raises(ValueError, match="Missing provider"):
        install_ort.main()
    assert not output.exists()


@pytest.mark.parametrize("main,aliases,provider", [
    ("libonnxruntime.so.1.23.2", ["libonnxruntime.so", "libonnxruntime.so.1"],
     "libonnxruntime_providers_shared.so"),
    ("libonnxruntime.1.23.2.dylib", ["libonnxruntime.dylib"],
     "libonnxruntime_providers_shared.dylib"),
])
def test_extract_preserves_real_libraries_and_notices_without_expanding_links(
    tmp_path, main, aliases, provider
):
    source = tmp_path / "ort.tgz"
    with tarfile.open(source, "w:gz") as archive:
        # Upstream aliases can precede the file they point at.
        for alias in aliases:
            entry = tarfile.TarInfo("ort/lib/" + alias)
            entry.type = tarfile.SYMTYPE
            entry.linkname = main
            archive.addfile(entry)
        for name, data in [("lib/" + main, b"main"), ("lib/" + provider, b"provider"),
                           ("LICENSE", b"license"), ("ThirdPartyNotices.txt", b"notices"),
                           ("lib/libonnxruntime.a", b"static"), ("include/header.h", b"header")]:
            entry = tarfile.TarInfo("ort/" + name)
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
    destination = tmp_path / "runtime"
    destination.mkdir()
    runtime.extract_ort(source, destination)
    assert {p.name for p in destination.iterdir()} == {
        main, provider, "LICENSE", "ThirdPartyNotices.txt"
    }
    assert (destination / main).read_bytes() == b"main"
    assert (destination / provider).read_bytes() == b"provider"


def test_legacy_bundle_drops_identical_aliases_but_retains_distinct_libraries(tmp_path):
    for name, data in [("libonnxruntime.so.1.23.2", b"main"),
                       ("libonnxruntime.so.1", b"main"),
                       ("libonnxruntime.so", b"custom"),
                       ("libonnxruntime_providers_shared.so", b"provider")]:
        (tmp_path / name).write_bytes(data)
    selected = {p.name for p in ort_library_files(tmp_path)}
    assert selected == {"libonnxruntime.so.1.23.2", "libonnxruntime.so",
                        "libonnxruntime_providers_shared.so"}


def test_external_soname_only_bundle_remains_usable(tmp_path):
    (tmp_path / "libonnxruntime.so.1").write_bytes(b"main")
    assert [p.name for p in ort_library_files(tmp_path)] == ["libonnxruntime.so.1"]


def test_windows_provider_payload_remains_intact(tmp_path):
    names = ["onnxruntime.dll", "onnxruntime_providers_cuda.dll", "onnxruntime_providers_shared.dll"]
    for name in names:
        (tmp_path / name).write_bytes(b"dll")
    assert {p.name for p in ort_library_files(tmp_path)} == set(names)


def test_windows_archive_still_delivers_providers_and_notices(tmp_path):
    source = tmp_path / "ort.zip"
    files = {"lib/onnxruntime.dll": b"main", "lib/onnxruntime_providers_cuda.dll": b"cuda",
             "LICENSE": b"license", "ThirdPartyNotices.txt": b"notices",
             "lib/onnxruntime.pdb": b"symbols"}
    with zipfile.ZipFile(source, "w") as archive:
        for name, data in files.items():
            archive.writestr("ort/" + name, data)
    destination = tmp_path / "runtime"
    destination.mkdir()
    runtime.extract_ort(source, destination)
    assert {p.name for p in destination.iterdir()} == {
        "onnxruntime.dll", "onnxruntime_providers_cuda.dll", "LICENSE", "ThirdPartyNotices.txt"
    }

def test_archive_mirror_uses_existing_digest_when_the_release_is_missing(tmp_path, monkeypatch):
    primary, mirror = "https://primary.example/ort", "https://mirror.example/ort"
    destination = tmp_path / "ort.tgz"
    payload = b"pinned archive"
    attempted = []

    def open_url(url, *, timeout):
        attempted.append(url)
        if url == primary:
            raise HTTPError(url, 404, "Not Found", {}, io.BytesIO())
        return io.BytesIO(payload)

    monkeypatch.setattr(runtime.urllib.request, "urlopen", open_url)
    with pytest.raises(ValueError, match="checksum differs"):
        runtime.download(primary, destination, "0" * 64, fallback_url=mirror)
    assert not destination.exists()
    runtime.download(primary, destination, hashlib.sha256(payload).hexdigest(), fallback_url=mirror)
    assert destination.read_bytes() == payload
    assert attempted == [primary, mirror, primary, mirror]
