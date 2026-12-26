import os
import ctypes
from functools import lru_cache
import gc
import uuid
import platform

import cv2
from PIL import Image
import numpy as np

from rapid_doc.model.common.utils import import_package


def _cpu_vendor_from_text(text):
    text = (text or "").lower()
    if any(keyword in text for keyword in ("genuineintel", "intel(r)", "intel64", "intel ")):
        return "intel"
    if any(keyword in text for keyword in ("authenticamd", "amd", "ryzen", "epyc", "threadripper")):
        return "amd"
    if "apple" in text:
        return "apple"
    return None


def get_cpu_vendor():
    """
    获取当前 CPU 厂商，无法识别时返回 None。
    """
    candidates = [
        os.getenv("PROCESSOR_IDENTIFIER", ""),
        platform.processor(),
        platform.uname().processor,
    ]

    if os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                candidates.append(f.read(4096))
        except OSError:
            pass

    for candidate in candidates:
        vendor = _cpu_vendor_from_text(candidate)
        if vendor:
            return vendor
    return None

def crop_img(input_res, input_img: np.ndarray, crop_paste_x=0, crop_paste_y=0, layout_shape_mode="auto"):

    crop_xmin, crop_ymin = int(input_res['poly'][0]), int(input_res['poly'][1])
    crop_xmax, crop_ymax = int(input_res['poly'][4]), int(input_res['poly'][5])

    # Calculate new dimensions
    crop_new_width = crop_xmax - crop_xmin + crop_paste_x * 2
    crop_new_height = crop_ymax - crop_ymin + crop_paste_y * 2

    # Create a white background array
    return_image = np.ones((crop_new_height, crop_new_width, 3), dtype=np.uint8) * 255

    # Crop the original image using numpy slicing
    cropped_img = input_img[crop_ymin:crop_ymax, crop_xmin:crop_xmax]

    polygon = input_res.get("polygon_points")
    if layout_shape_mode != "rect" and polygon:
        polygon = np.array(polygon, dtype=np.int32)
        if polygon.ndim == 1:
            polygon = polygon.reshape((-1, 2))
        polygon = polygon.reshape((-1, 1, 2))
        polygon = polygon - np.array([crop_xmin, crop_ymin])
        mask = np.zeros(cropped_img.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [polygon], 1)
        mask = mask.astype(bool)
        cropped_img = cropped_img.copy()
        cropped_img[~mask] = 255

    # Paste the cropped image onto the white background
    return_image[crop_paste_y:crop_paste_y + (crop_ymax - crop_ymin),
    crop_paste_x:crop_paste_x + (crop_xmax - crop_xmin)] = cropped_img

    return_list = [crop_paste_x, crop_paste_y, crop_xmin, crop_ymin, crop_xmax, crop_ymax, crop_new_width,
                   crop_new_height]
    return return_image, return_list

def get_coords_and_area(block_with_poly):
    """Extract coordinates and area from a table."""
    xmin, ymin = int(block_with_poly['poly'][0]), int(block_with_poly['poly'][1])
    xmax, ymax = int(block_with_poly['poly'][4]), int(block_with_poly['poly'][5])
    area = (xmax - xmin) * (ymax - ymin)
    return xmin, ymin, xmax, ymax, area


def calculate_intersection(box1, box2):
    """Calculate intersection coordinates between two boxes."""
    intersection_xmin = max(box1[0], box2[0])
    intersection_ymin = max(box1[1], box2[1])
    intersection_xmax = min(box1[2], box2[2])
    intersection_ymax = min(box1[3], box2[3])

    # Check if intersection is valid
    if intersection_xmax <= intersection_xmin or intersection_ymax <= intersection_ymin:
        return None

    return intersection_xmin, intersection_ymin, intersection_xmax, intersection_ymax


def is_inside(small_box, big_box, overlap_threshold=0.8):
    """Check if small_box is inside big_box by at least overlap_threshold."""
    intersection = calculate_intersection(small_box[:4], big_box[:4])

    if not intersection:
        return False

    intersection_xmin, intersection_ymin, intersection_xmax, intersection_ymax = intersection
    intersection_area = (intersection_xmax - intersection_xmin) * (intersection_ymax - intersection_ymin)

    # Check if overlap exceeds threshold
    return intersection_area >= overlap_threshold * small_box[4]


def get_res_list_from_layout_res(layout_res, np_img, overlap_threshold=0.8):
    """Extract OCR, table and other regions from layout results."""
    ocr_res_list = []
    table_res_list = []
    single_page_mfdetrec_res = []
    image_res_list = []

    # Categorize regions
    for i, res in enumerate(layout_res):
        category_id = int(res['category_id'])
        if category_id in [3] and res.get("original_label") != "seal":  # Image regions (exclude overlapping seals)
            image_res_list.append(res)
        if category_id in [8, 13, 14]:  # Formula regions
            res['bbox'] = [int(res['poly'][0]), int(res['poly'][1]), int(res['poly'][4]), int(res['poly'][5])]
            single_page_mfdetrec_res.append(res)
        # elif category_id in [0, 2, 4, 6, 7, 3]:  # OCR regions # 相信版面结果，图片就是图片，不再尝试转为文本块
        elif category_id in [0, 1, 2, 4, 6, 7, 9]:  # OCR regions
            ocr_res_list.append(res)
        elif category_id == 5:  # Table regions
            table_res_list.append(res)

    # 找出所有在表格内的图片框
    for img_idx, img_box in enumerate(image_res_list):
        for tbl_idx, tbl_box in enumerate(table_res_list):
            if is_inside(get_coords_and_area(img_box), get_coords_and_area(tbl_box), overlap_threshold):
                if 'layout_image_list' not in tbl_box:
                    tbl_box['layout_image_list'] = []
                fill_image_dict = {
                    "uuid": str(uuid.uuid4()),
                    "poly": img_box['poly'],
                    'pil_image': Image.fromarray(crop_img(img_box, np_img)[0]),
                }
                tbl_box['layout_image_list'].append(fill_image_dict)

    return ocr_res_list, table_res_list, single_page_mfdetrec_res


_pages_since_cleanup = 0


def clean_batch_memory(device, pages):
    """Amortize full collections for short documents, retaining low-memory cleanup."""
    global _pages_since_cleanup
    if os.getenv("MINERU_DONOT_CLEAN_MEM") is not None:
        return
    _pages_since_cleanup += pages
    if _pages_since_cleanup >= 16 or _low_vram(device):
        _pages_since_cleanup = 0
        clean_memory(device)


def _low_vram(device, threshold=8):
    total = get_vram(device)
    if total is None:
        return str(device).startswith("cuda")
    return round(total) <= int(os.getenv("MINERU_VRAM_THRESHOLD", threshold))


def clean_memory(device='cuda'):
    gc.collect()


def clean_vram(device, vram_threshold=8):
    if _low_vram(device, vram_threshold):
        clean_memory(device)


@lru_cache(maxsize=None)
def _cuda_memory_gib(index):
    """Query the visible CUDA ordinal without creating a CUDA context."""
    try:
        driver = (ctypes.WinDLL("nvcuda.dll") if os.name == "nt"
                  else ctypes.CDLL("libcuda.so.1"))
        device = ctypes.c_int()
        size = ctypes.c_size_t()
        if (driver.cuInit(0) == 0
                and driver.cuDeviceGet(ctypes.byref(device), index) == 0
                and driver.cuDeviceTotalMem_v2(ctypes.byref(size), device) == 0):
            return size.value / (1024 ** 3)
    except (OSError, AttributeError):
        pass
    return None


def get_vram(device):
    kind, _, ordinal = str(device).partition(":")
    if kind not in ("cuda", "npu"):
        return None
    override = os.getenv("MINERU_VIRTUAL_VRAM_SIZE")
    if override:
        return int(override)
    return _cuda_memory_gib(int(ordinal or 0)) if kind == "cuda" else None
