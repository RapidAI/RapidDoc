import os
import time

import cv2
import numpy as np
os.environ["RAPID_DOC_DEVICE_MODE"] = "cuda" # cpu、cuda、npu、all（all只是用来下载）
from rapid_doc.model.ocr.rapid_ocr import RapidOcrModel
from rapid_doc.utils.ocr_utils import get_rotate_crop_image
from rapidocr import EngineType as OCREngineType, OCRVersion, ModelType as OCRModelType

if __name__ == '__main__':
    ocr_config = {
        # 新增的自定义参数
        "engine_type": OCREngineType.ONNXRUNTIME, # 统一设置推理引擎 总运行时间: 5.039876222610474秒
        # "engine_type": OCREngineType.OPENVINO,  # 统一设置推理引擎 总运行时间: 4.724567413330078秒
        # "engine_type": OCREngineType.TORCH,  # 统一设置推理引擎 总运行时间: 4.724567413330078秒
    }
    ocr_model = RapidOcrModel(ocr_config=ocr_config)
    bgr_image = cv2.imread('reader_order_01.png')
    start_time = time.time()
    det_res = ocr_model.ocr(bgr_image, rec=False)[0]

    rec_img_list = []
    for dt_box in det_res:
        rec_img_list.append(
            {
                "cropped_img": get_rotate_crop_image(
                    bgr_image, np.asarray(dt_box, dtype=np.float32)
                ),
                "dt_box": np.asarray(dt_box, dtype=np.float32),
            }
        )
    cropped_img_list = [item["cropped_img"] for item in rec_img_list]
    ocr_res_list = ocr_model.ocr(cropped_img_list, det=False, tqdm_enable=False)[0]
    print(ocr_res_list)
    print(f"总运行时间: {time.time() - start_time}秒")
