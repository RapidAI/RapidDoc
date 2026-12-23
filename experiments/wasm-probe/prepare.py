"""Fetch the pinned OCR fixtures and extract the embedded recognition alphabet."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import onnx

root = Path(__file__).resolve().parent
assets = root / "assets"
assets.mkdir(exist_ok=True)
manifest = root.parents[1] / "rust/rapiddoc-inference/models.json"
models = json.loads(manifest.read_text(encoding="utf-8"))["models"]
for kind in ("det", "rec"):
    item = models[f"pp_ocrv6_{kind}_small"]
    path = assets / item["filename"]
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(item["url"], timeout=120) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ValueError(f"SHA256 mismatch: {path}")
    if not path.exists():
        path.write_bytes(data)
    if kind == "rec":
        metadata = onnx.load_from_string(data).metadata_props
        keys = next(prop.value for prop in metadata if prop.key == "character")
        (assets / "keys.txt").write_bytes(keys.encode("utf-8"))
