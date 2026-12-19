import numpy as np
from PIL import Image

from rapid_doc.model.common.image import InputType, LoadImage as BaseLoadImage, LoadImageError

__all__ = ["InputType", "LoadImage", "LoadImageError"]


class LoadImage(BaseLoadImage):
    # Table models consume PIL pixels in their original channel order.
    def img_to_ndarray(self, img: Image.Image) -> np.ndarray:
        return np.array(img.convert("L") if img.mode == "1" else img)
