"""Run inside a network-isolated, freshly started Auto image via docker exec."""
import hashlib
import os
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import onnxruntime as ort
import requests
from rapid_doc.model.common.registry import catalog, model_directory
from rapid_doc.utils.download_file import CPU_MODEL


def verify_weights():
    data = catalog()
    entries = [
        *data["common"].values(),
        data["layout"]["pp_doclayoutv4"],
        data["formula"]["onnxruntime"]["rapid_formula_m"],
        data["formula"]["onnxruntime"]["rapid_formula_pdf"],
    ]
    expected = {Path(e["model_dir_or_path"]).name: e["SHA256"] for e in entries}
    expected.update(data["table"]["lynxtsr"]["SHA256"])
    if set(expected) != {Path(name).name for name in CPU_MODEL}:
        raise ValueError("Default model selection changed; review offline coverage")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    for name, digest in expected.items():
        path = model_directory() / name
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Model checksum mismatch: {path}")
        session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        print("Verified", name, path.stat().st_size, len(session.get_inputs()), flush=True)
        del session


def verify_api(release):
    url = "http://127.0.0.1:8888"
    for _ in range(120):
        try:
            health = requests.get(url + "/health", timeout=5).json()
            break
        except requests.ConnectionError:
            time.sleep(1)
    else:
        raise RuntimeError("API failed to start")
    if health["status"] != "healthy" or health["version"] != release:
        raise RuntimeError(health)
    print("Healthy", health, flush=True)
    for name, first, last in [("thesis", 5, 7), ("scan", 0, 0)]:
        start = time.monotonic()
        with open(f"/tmp/{name}.pdf", "rb") as sample:
            response = requests.post(
                url + "/file_parse", files={"files": (name + ".pdf", sample, "application/pdf")},
                data={"start_page_id": first, "end_page_id": last, "return_images": "false"},
                timeout=1800,
            )
        if not response.ok:
            raise RuntimeError(response.text[:1000])
        md = response.json()["results"][name]["md_content"]
        if not md or len(md.strip()) < 20:
            raise ValueError(f"No meaningful text in {name}")
        if name == "thesis" and ("\\frac" not in md or "<table" not in md):
            raise ValueError("Missing formula or table in thesis")
        print(name, len(md), hashlib.sha256(md.encode()).hexdigest(),
              round(time.monotonic() - start, 1), "seconds", flush=True)


if __name__ == "__main__":
    arch, release = sys.argv[1:]
    if os.environ.get("MINERU_DEVICE_MODE") != "auto":
        raise ValueError("Expected Auto image")
    version("onnxruntime-ep-webgpu")
    if platform.machine() != {"amd64": "x86_64", "arm64": "aarch64"}[arch]:
        raise ValueError("Wrong CPU architecture")
    if version("rapid-doc") != release:
        raise ValueError("Wrong wheel version")
    verify_weights()
    verify_api(release)
