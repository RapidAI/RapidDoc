from pathlib import Path
from typing import Union

import cv2
import numpy as np

from rapid_doc.model.common.utils import get_file_sha256, import_package, is_url, mkdir, read_yaml

__all__ = ['get_file_sha256', 'import_package', 'is_url', 'mkdir', 'read_yaml', 'save_img']


def save_img(save_path: Union[str, Path], img: np.ndarray):
    if not Path(save_path).parent.exists():
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(save_path), img)
