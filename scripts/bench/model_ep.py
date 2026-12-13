"""Smoke benchmark for Python models. Run one provider per process, with local weights."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np


def sample(task, models):
    image = np.full((480, 640, 3), 255, np.uint8)
    cv2.putText(image, "RapidDoc 123", (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
    if task == "orientation":
        from rapid_doc.model.orientation.rapid_orientation_model import RapidOrientationModel

        engine = RapidOrientationModel().orientation_engine
        return lambda: engine(image)[0]
    if task in ("ocr", "seal"):
        from rapid_doc.model.ocr.rapid_ocr import RapidOcrModel

        engine = RapidOcrModel(is_seal=task == "seal")
        return lambda: engine(image)[1]
    if task == "layout":
        from rapid_doc.model.layout.rapid_layout import RapidLayoutModel

        engine = RapidLayoutModel({"model_type": "pp_doclayoutv4",
                                   "model_dir_or_path": str(models / "pp_doclayoutv4.onnx")})
        return lambda: [block["original_label"] for block in engine.predict(image)]
    if task == "formula":
        from rapid_doc.model.formula.rapid_formula_model import RapidFormulaModel

        image.fill(255)
        cv2.putText(image, "x+y=2", (40, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
        engine = RapidFormulaModel({"model_dir_or_path": str(models / "pp_formulanet_plus_m.onnx")})
        return lambda: engine.predict(image[:130, :310])

    from rapid_doc.model.table.rapid_table import RapidTableModel

    for y in (10, 210, 410):
        cv2.line(image, (10, y), (610, y), (0, 0, 0), 2)
    for x in (10, 310, 610):
        cv2.line(image, (x, 10), (x, 410), (0, 0, 0), 2)
    directory = models / "lynxtsr" if (models / "lynxtsr").is_dir() else models
    path = directory if task == "lynxtsr" else models / "slanet-plus.onnx"
    engine = RapidTableModel(None, {"model_type": task, "model_dir_or_path": str(path),
                                    "lynxtsr_ocr_refine": False})
    ocr = [[[[40, 40], [230, 40], [230, 90], [40, 90]]], ["test"], [0.98]]
    return lambda: engine.predict(image, ocr_result=ocr, skip_table_orientation=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["cpu", "dml", "webgpu", "cuda", "auto"])
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=5)
    tasks = ["orientation", "ocr", "seal", "slanet_plus", "lynxtsr", "layout", "formula"]
    parser.add_argument("--tasks", nargs="+", choices=tasks, default=tasks)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    os.environ["RAPID_DOC_DEVICE_MODE"] = args.device
    os.environ["RAPID_MODELS_DIR"] = str(args.models.resolve())
    for task in args.tasks:
        start = perf_counter()
        predict = sample(task, args.models.resolve())
        predict()
        cold = perf_counter() - start
        timings = []
        for _ in range(args.runs):
            start = perf_counter()
            result = predict()
            timings.append((perf_counter() - start) * 1000)
            if task != "seal" and not result:
                raise RuntimeError(f"{task} produced no output")
        print(json.dumps(dict(device=args.device, task=task, cold_s=round(cold, 3),
                              median_ms=round(median(timings), 2), output=str(result)[:160])), flush=True)
        del predict


if __name__ == "__main__":
    main()
