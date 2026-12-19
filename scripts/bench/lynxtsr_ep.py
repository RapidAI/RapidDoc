"""Compare LynxTSR grids on OmniDocBench table crops. No OCR or page detection."""
import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


def table_crops(dataset):
    pages = json.loads((dataset / "OmniDocBench.json").read_text(encoding="utf-8"))
    for page in pages:
        filename = page["page_info"]["image_path"]
        image = None
        for idx, item in enumerate(page["layout_dets"]):
            if item["category_type"] != "table" or item.get("ignore"):
                continue
            if image is None:
                encoded = np.fromfile(dataset / "images" / filename, dtype=np.uint8)
                image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"Cannot decode {filename}")
            points = np.asarray(item["poly"]).reshape(-1, 2)
            x0, y0 = np.maximum(0, np.floor(points.min(axis=0)).astype(int))
            x1, y1 = np.ceil(points.max(axis=0)).astype(int)
            yield filename, idx, image[y0:y1, x0:x1].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["auto", "cpu", "dml", "webgpu", "cuda"])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True, help="Directory with lynxtsr_eyes_splitter.onnx and lynxtsr_head.onnx")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ["RAPID_DOC_DEVICE_MODE"] = args.device
    from rapid_doc.model.table.rapid_table import RapidTableModel

    config = {"model_type": "lynxtsr", "model_dir_or_path": str(args.models.resolve())}
    model = RapidTableModel(None, config).table_model.table_structure
    with args.output.open("w", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=1) as pool:
        for name, idx, image in table_crops(args.dataset):
            start = perf_counter()
            grid, rows, columns = model.detect_grid(image, pool)
            elapsed = (perf_counter() - start) * 1000
            structure = [np.asarray(grid).tolist(), list(rows), list(columns)]
            digest = hashlib.sha256(json.dumps(structure).encode()).hexdigest()
            print(json.dumps(dict(page=name, index=idx, ms=elapsed, grid=digest)), file=out, flush=True)


if __name__ == "__main__":
    main()
