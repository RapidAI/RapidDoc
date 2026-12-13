import os
from pathlib import Path
import numpy as np
from rapid_doc.model.orientation.rapid_orientation import RapidOrientation


def _mostly_vertical(boxes):
    if boxes is None or len(boxes) < 8:
        return False
    points = np.asarray(boxes, dtype=np.float32)
    if points.shape != (len(boxes), 4, 2):
        return False
    edges = np.linalg.norm(points - np.roll(points, -1, axis=1), axis=2)
    w, h = edges[:, ::2].max(axis=1), edges[:, 1::2].max(axis=1)
    tall = np.count_nonzero((w >= 2) & (h >= 1.4 * w) & (h <= 10 * w))
    return tall >= 8 and 3 * tall >= 2 * len(boxes)


class RapidOrientationModel:
    def __init__(self):
        rapid_doc_dir = Path(os.path.abspath(__file__)).parent.parent.parent
        self.orientation_engine = RapidOrientation(model_path=str(rapid_doc_dir / 'resources' / 'rapid_orientation.onnx'))

    def predict(self, input_img, det_res=None, *, table_mode=False, verify_direction=None):
        height, width = input_img.shape[:2]
        if width <= 0 or height / width <= 1.2:
            return '0'
        if not table_mode:
            return self.orientation_engine(input_img)[0]
        label, score, margin, _ = self.orientation_engine.predict_scores(input_img)
        if label not in ('90', '270'):
            return '0'
        if score >= .9 and margin >= .2:
            return label
        if verify_direction is not None:
            # Geometry can request a second opinion, never rotate on its own.
            if score >= .7 and margin >= .4:
                return verify_direction(label)
            if score >= .55 and margin >= .15 and _mostly_vertical(det_res):
                return verify_direction(label)
        return '0'
