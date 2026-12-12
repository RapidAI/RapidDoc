# Copyright (c) Opendatalab. All rights reserved.
import os
import ctypes
import math
import atexit
import threading
import uuid
from io import BytesIO

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from loguru import logger
from PIL import Image, ImageOps

from rapid_doc.data.data_reader_writer import FileBasedDataWriter
from rapid_doc.utils.check_sys_env import is_windows_environment
from rapid_doc.utils.os_env_config import get_load_images_timeout
from rapid_doc.utils.pdf_reader import image_to_b64str, image_to_bytes, page_to_image
from rapid_doc.utils.enum_class import ImageType, CategoryId, ContentType
from rapid_doc.utils.hash_utils import str_sha256
from rapid_doc.utils.pdf_page_id import get_end_page_id
from rapid_doc.utils import PyPDFium2Parser
from rapid_doc.utils.boxbase import calculate_iou
from rapid_doc.utils.pdfium_guard import close_pdfium_child, pdfium_guard

from concurrent.futures import ProcessPoolExecutor, TimeoutError as FuturesTimeoutError
from concurrent.futures.process import BrokenProcessPool
import multiprocessing


DEFAULT_PDF_IMAGE_DPI = 200
DEFAULT_MAX_PDF_RENDER_PROCESSES = 3
DEFAULT_MIN_PAGES_PER_RENDER_PROCESS = 30

_pdf_render_executor = None
_pdf_render_executor_lock = threading.Lock()


def _get_positive_env_int(name, default):
    try:
        return max(1, int(os.getenv(name, default)))
    except (TypeError, ValueError):
        logger.warning(f"Invalid {name}, fallback to {default}")
        return default


def _calculate_render_process_count(total_pages, requested_threads, cpu_count=None):
    """按页数限制单个 PDF 占用的共享渲染 worker 数。"""
    max_processes = _get_positive_env_int(
        "MINERU_PDF_MAX_RENDER_PROCESSES", DEFAULT_MAX_PDF_RENDER_PROCESSES
    )
    min_pages = _get_positive_env_int(
        "MINERU_PDF_MIN_PAGES_PER_RENDER_PROCESS",
        DEFAULT_MIN_PAGES_PER_RENDER_PROCESS,
    )
    available_cpus = max(1, cpu_count if cpu_count is not None else (os.cpu_count() or 1))
    processes_by_pages = max(1, (total_pages + min_pages - 1) // min_pages)
    return min(max(1, requested_threads), max_processes, available_cpus, processes_by_pages)


def _create_pdf_render_executor(max_workers):
    """使用 spawn，避免 fork 继承 PDFium/ONNX/OpenCV 等 native 运行时状态。"""
    if os.name != "nt" and multiprocessing.get_start_method() != "spawn":
        return ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=multiprocessing.get_context("spawn"),
        )
    return ProcessPoolExecutor(max_workers=max_workers)


def _get_pdf_render_executor(max_workers):
    global _pdf_render_executor
    with _pdf_render_executor_lock:
        if _pdf_render_executor is None:
            _pdf_render_executor = _create_pdf_render_executor(max_workers)
        return _pdf_render_executor


def shutdown_pdf_render_executor(wait=True):
    """关闭共享渲染池；池损坏时可安全回收并在下次请求重建。"""
    global _pdf_render_executor
    with _pdf_render_executor_lock:
        executor = _pdf_render_executor
        _pdf_render_executor = None
    if executor is not None:
        try:
            executor.shutdown(wait=wait, cancel_futures=True)
        except Exception as exc:
            logger.warning(f"Failed to shutdown PDF render executor: {exc}")


atexit.register(shutdown_pdf_render_executor)

def _content_dpi(page, base, candidate):
    """Inspect scan resolution without decoding pixels. Caller holds the PDFium lock."""
    from rapid_doc._vendor.docvortex_core.document.pdf.native_coordinates import (
        _get_raw_object_matrix, _multiply_pdf_matrices,
    )

    stack = [(page.raw, 0, (1, 0, 0, 1, 0, 0))]
    remaining, paths, source = 256, 0, 0.0
    while stack:
        container, depth, parent = stack.pop()
        count = (pdfium_c.FPDFFormObj_CountObjects if depth else pdfium_c.FPDFPage_CountObjects)(container)
        if depth > 15 or not 0 <= count <= remaining:
            return base
        remaining -= count
        get_object = pdfium_c.FPDFFormObj_GetObject if depth else pdfium_c.FPDFPage_GetObject
        for index in range(count):
            obj = get_object(container, index)
            if not obj:
                return base
            kind = pdfium_c.FPDFPageObj_GetType(obj)
            if kind == pdfium_c.FPDF_PAGEOBJ_TEXT:
                if pdfium_c.FPDFTextObj_GetTextRenderMode(obj) != pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE:
                    return candidate
            elif kind == pdfium_c.FPDF_PAGEOBJ_PATH:
                fill, stroke = ctypes.c_int(), ctypes.c_int()
                if not pdfium_c.FPDFPath_GetDrawMode(obj, ctypes.byref(fill), ctypes.byref(stroke)):
                    return base
                if fill.value or stroke.value:
                    paths += 1
                    if paths > 1 or pdfium_c.FPDFPath_CountSegments(obj) > 5:
                        return candidate
            elif kind in (pdfium_c.FPDF_PAGEOBJ_FORM, pdfium_c.FPDF_PAGEOBJ_IMAGE):
                local = _get_raw_object_matrix(obj)
                if local is None:
                    return base
                matrix = _multiply_pdf_matrices(local, parent)
                if kind == pdfium_c.FPDF_PAGEOBJ_FORM:
                    stack.append((obj, depth + 1, matrix))
                    continue
                w, h = ctypes.c_uint(), ctypes.c_uint()
                if not pdfium_c.FPDFImageObj_GetImagePixelSize(obj, ctypes.byref(w), ctypes.byref(h)):
                    return base
                x, y = math.hypot(*matrix[:2]), math.hypot(*matrix[2:4])
                if not w.value or not h.value or not all(math.isfinite(v) and v > 1e-6 for v in (x, y)):
                    return base
                source = max(source, w.value * 72 / x, h.value * 72 / y)
            else:
                return base
    return candidate if paths and not source else min(candidate, max(base, source))


def _model_render_dpi(page, dpi):
    """Fit small pages to A4 within the available scan resolution."""
    if os.getenv("RAPIDDOC_PDF_AUTO_UPSCALE", "").strip().lower() not in {"1", "true", "yes", "on"}:
        return dpi
    if not 0 < dpi < 320:
        return dpi
    with pdfium_guard():
        short, long = sorted(page.get_size())
        if short <= 0:
            return dpi
        ratio = min(595.276 / short, 841.890 / long)
        if ratio <= 1.01:
            return dpi
        return _content_dpi(page, dpi, min(320, dpi * ratio))


def pdf_page_to_image(page: pdfium.PdfPage, dpi=200, image_type=ImageType.PIL) -> dict:
    """Convert pdfium.PdfDocument to image, Then convert the image to base64.

    Args:
        page (_type_): pdfium.PdfPage
        dpi (int, optional): reset the dpi of dpi. Defaults to 200.
        image_type (ImageType, optional): The type of image to return. Defaults to ImageType.PIL.

    Returns:
        dict:  {'img_base64': str, 'img_pil': pil_img, 'scale': float }
    """
    pil_img, scale = page_to_image(page, dpi=_model_render_dpi(page, dpi))
    image_dict = {
        "scale": scale,
    }
    if image_type == ImageType.BASE64:
        try:
            image_dict["img_base64"] = image_to_b64str(pil_img)
        finally:
            pil_img.close()
    else:
        image_dict["img_pil"] = pil_img

    return image_dict


def _load_images_from_pdf_worker(pdf_bytes, dpi, start_page_id, end_page_id, image_type):
    """用于进程池的包装函数"""
    return load_images_from_pdf_core(pdf_bytes, dpi, start_page_id, end_page_id, image_type)


def load_images_from_pdf(
        pdf_bytes: bytes,
        dpi=200,
        start_page_id=0,
        end_page_id=None,
        image_type=ImageType.PIL,
        timeout=None,
        threads=4,
):
    """带超时控制的 PDF 转图片函数,支持多进程加速

    Args:
        pdf_bytes (bytes): PDF 文件的 bytes
        dpi (int, optional): reset the dpi of dpi. Defaults to 200.
        start_page_id (int, optional): 起始页码. Defaults to 0.
        end_page_id (int | None, optional): 结束页码. Defaults to None.
        image_type (ImageType, optional): 图片类型. Defaults to ImageType.PIL.
        timeout (int | None, optional): 超时时间(秒)。如果为 None，则从环境变量 MINERU_PDF_LOAD_IMAGES_TIMEOUT 读取，若未设置则默认为 300 秒。
        threads (int): 进程数,默认 4

    Raises:
        TimeoutError: 当转换超时时抛出
    """
    with PyPDFium2Parser.lock:
        pdf_doc = pdfium.PdfDocument(pdf_bytes)
        pdf_doc_len = len(pdf_doc)

    concurrency_enabled = os.getenv('MINERU_PDF_CONCURRENCY_ENABLED', 'true')
    # 检测是否为 Windows 环境
    # 检测是否为守护进程 (Daemon) Celery 的 worker 进程通常是 daemon，无法再创建子进程
    if (concurrency_enabled.lower() not in ['true', '1', 'yes'] or
            is_windows_environment() or multiprocessing.current_process().daemon):
        # 不使用多进程
        return load_images_from_pdf_core(
            pdf_bytes,
            dpi,
            start_page_id,
            get_end_page_id(end_page_id, pdf_doc_len),
            image_type
        ), pdf_doc
    else:
        if timeout is None:
            timeout = get_load_images_timeout()
        end_page_id = get_end_page_id(end_page_id, pdf_doc_len)

        # 计算总页数
        total_pages = end_page_id - start_page_id + 1

        # 共享池限制容器内总进程数；短 PDF 不再为每一页创建一个进程。
        actual_threads = _calculate_render_process_count(total_pages, threads)

        # 根据实际进程数分组页面范围
        pages_per_thread = max(1, total_pages // actual_threads)
        page_ranges = []

        for i in range(actual_threads):
            range_start = start_page_id + i * pages_per_thread
            if i == actual_threads - 1:
                # 最后一个进程处理剩余所有页面
                range_end = end_page_id
            else:
                range_end = start_page_id + (i + 1) * pages_per_thread - 1

            page_ranges.append((range_start, range_end))

        logger.info(f"PDF to images using {actual_threads} processes, page ranges: {page_ranges}")

        executor = _get_pdf_render_executor(
            _get_positive_env_int(
                "MINERU_PDF_MAX_RENDER_PROCESSES", DEFAULT_MAX_PDF_RENDER_PROCESSES
            )
        )
        futures = []
        try:
            for range_start, range_end in page_ranges:
                future = executor.submit(
                    _load_images_from_pdf_worker,
                    pdf_bytes,
                    dpi,
                    range_start,
                    range_end,
                    image_type
                )
                futures.append((range_start, future))

            # 收集结果并按页码排序
            all_results = []
            for range_start, future in futures:
                images_list = future.result(timeout=timeout)
                all_results.append((range_start, images_list))

            all_results.sort(key=lambda x: x[0])
            images_list = []
            for _, imgs in all_results:
                images_list.extend(imgs)

            return images_list, pdf_doc
        except FuturesTimeoutError:
            with PyPDFium2Parser.lock:
                pdf_doc.close()
            shutdown_pdf_render_executor(wait=False)
            raise TimeoutError(f"PDF to images conversion timeout after {timeout}s")
        except BrokenProcessPool:
            with PyPDFium2Parser.lock:
                pdf_doc.close()
            shutdown_pdf_render_executor(wait=False)
            raise
        except Exception:
            with PyPDFium2Parser.lock:
                pdf_doc.close()
            raise

def load_images_from_pdf_core(
    pdf_bytes: bytes,
    dpi=200,
    start_page_id=0,
    end_page_id=None,
    image_type=ImageType.PIL,  # PIL or BASE64
):
    images_list = []
    with PyPDFium2Parser.lock:
        pdf_doc = pdfium.PdfDocument(pdf_bytes)
        pdf_page_num = len(pdf_doc)
        end_page_id = get_end_page_id(end_page_id, pdf_page_num)

    try:
        for index in range(start_page_id, end_page_id + 1):
            # logger.debug(f"Converting page {index}/{pdf_page_num} to image")
            page = None
            with PyPDFium2Parser.lock:
                page = pdf_doc[index]
            try:
                image_dict = pdf_page_to_image(page, dpi=dpi, image_type=image_type)
                images_list.append(image_dict)
            finally:
                if page is not None:
                    with PyPDFium2Parser.lock:
                        page.close()
    finally:
        with PyPDFium2Parser.lock:
            pdf_doc.close()

    return images_list


def cut_image(span, ori_image_list, extract_original_image, extract_original_image_iou_thresh, page_num: int, page_pil_img, return_path, image_writer: FileBasedDataWriter, scale=2):
    """从第page_num页的page中，根据bbox进行裁剪出一张png图片，返回图片路径 save_path：需要同时支持s3和本地,
    图片存放在save_path下，文件名是:
    {page_num}_{bbox[0]}_{bbox[1]}_{bbox[2]}_{bbox[3]}.png , bbox内数字取整。"""
    bbox = span['bbox']
    crop_img = None
    if extract_original_image and span['type'] in [ContentType.IMAGE]:
        # 判断是否可以提取原始图片
        for ori_image in ori_image_list:
            if calculate_iou(bbox, ori_image['bbox']) >= extract_original_image_iou_thresh:
                crop_img = ori_image['pil_image']

    # 拼接文件名
    filename = f"{page_num}_{int(bbox[0])}_{int(bbox[1])}_{int(bbox[2])}_{int(bbox[3])}"

    # 老版本返回不带bucket的路径
    img_path = f"{return_path}_{filename}" if return_path is not None else None

    # 新版本生成平铺路径
    img_hash256_path = f"{str_sha256(img_path)}.png"
    # img_hash256_path = f'{img_path}.png'
    if not crop_img:
        crop_img = get_crop_img(bbox, page_pil_img, scale=scale)

    if crop_img.width <= 0 or crop_img.height <= 0:
        raise ValueError("empty image crop")
    img_bytes = image_to_bytes(crop_img, image_format="PNG")
    if not img_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("invalid encoded PNG")
    image_writer.write(img_hash256_path, img_bytes)
    return img_hash256_path


def get_crop_img(bbox: tuple, pil_img, scale=2):
    scale_bbox = (
        int(bbox[0] * scale),
        int(bbox[1] * scale),
        int(bbox[2] * scale),
        int(bbox[3] * scale),
    )
    return pil_img.crop(scale_bbox)


def get_crop_np_img(bbox: tuple, input_img, scale=2, return_list=False):

    if isinstance(input_img, Image.Image):
        np_img = np.asarray(input_img)
    elif isinstance(input_img, np.ndarray):
        np_img = input_img
    else:
        raise ValueError("Input must be a pillow object or a numpy array.")

    scale_bbox = (
        int(bbox[0] * scale),
        int(bbox[1] * scale),
        int(bbox[2] * scale),
        int(bbox[3] * scale),
    )
    if return_list:
        crop_xmin, crop_ymin, crop_xmax, crop_ymax = scale_bbox
        cropped_img = np_img[crop_ymin:crop_ymax, crop_xmin:crop_xmax]
        crop_new_height, crop_new_width = cropped_img.shape[:2]
        return_list = [0, 0, crop_xmin, crop_ymin, crop_xmax, crop_ymax, crop_new_width, crop_new_height]
        return np_img[scale_bbox[1]:scale_bbox[3], scale_bbox[0]:scale_bbox[2]], return_list

    return np_img[scale_bbox[1]:scale_bbox[3], scale_bbox[0]:scale_bbox[2]]

def images_bytes_to_pdf_bytes(image_bytes):
    # 内存缓冲区
    pdf_buffer = BytesIO()

    # 载入并转换所有图像为 RGB 模式
    image = Image.open(BytesIO(image_bytes))
    # 根据 EXIF 信息自动转正（处理手机拍摄的带 Orientation 标记的图片）
    image = ImageOps.exif_transpose(image) or image
    # 只在必要时转换
    if image.mode != "RGB":
        image = image.convert("RGB")

    # 第一张图保存为 PDF，其余追加
    image.save(
        pdf_buffer,
        format="PDF",
        resolution=DEFAULT_PDF_IMAGE_DPI,
        quality=95,
        subsampling=0,
    )

    # 获取 PDF bytes 并重置指针（可选）
    pdf_bytes = pdf_buffer.getvalue()
    pdf_buffer.close()
    layout_original_image = os.getenv('MINERU_LAYOUT_ORIGINAL_IMAGE', 'false')
    if (layout_original_image.lower() in ['true', '1', 'yes']):
        return {
            "pdf_bytes": pdf_bytes,
            "original_image": image,
        }
    return pdf_bytes

def get_ori_image(
        page: pdfium.PdfPage,
        max_depth: int = 15,
        render: bool = True,
        scale_to_original: bool = True,
) -> list:
    """
    从 PDF 中提取所有原始图片

    参数:
        max_depth: 搜索嵌套图像的最大层数
        render: 是否渲染图像（考虑 mask / 变换矩阵）
        scale_to_original: 渲染时是否缩放到原始分辨率
    """
    with PyPDFium2Parser.lock:
        images = list(
            page.get_objects(filter=(pdfium_c.FPDF_PAGEOBJ_IMAGE,), max_depth=max_depth)
        )
    images_list = []
    for image in images:
        # === 获取 bbox ===
        bbox, pil_image, bitmap = None, None, None
        try:
            with PyPDFium2Parser.lock:
                # PDF页面坐标系 左下角原点坐标 (x1, y1, x2, y2)
                x1, y1, x2, y2 = image.get_pos()
                page_width, page_height = page.get_size()

                width = abs(x2 - x1)
                height = abs(y2 - y1)
                # 过滤掉“点状”小图像
                MIN_IMAGE_WIDTH = 5
                MIN_IMAGE_HEIGHT = 5
                if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
                    continue
                # 转换为左上角原点坐标
                new_x1 = x1
                new_x2 = x2
                new_y1 = page_height - y2
                new_y2 = page_height - y1

                bbox = [new_x1, new_y1, new_x2, new_y2]
            # ❶ 检查是否支持 scale_to_original 参数
            from inspect import signature
            sig = signature(image.get_bitmap)
            kwargs = {}
            if "render" in sig.parameters:
                kwargs["render"] = render
            if "scale_to_original" in sig.parameters:
                kwargs["scale_to_original"] = scale_to_original
            with PyPDFium2Parser.lock:
                bitmap = image.get_bitmap(**kwargs)
                # PIL 对象必须脱离 PdfBitmap 的 native 缓冲区后才能关闭 bitmap。
                pil_image = bitmap.to_pil().copy()
        except Exception:
            pass
        finally:
            close_pdfium_child(bitmap)
            close_pdfium_child(image)
        if bbox and pil_image:
            images_list.append({
                "uuid": str(uuid.uuid4()),
                "bbox": bbox,
                "pil_image": pil_image,
            })
    return images_list

def save_table_fill_image(layout_dets: list[dict], table_fill_image_list: list[dict], page_img_md5, page_num, image_writer: FileBasedDataWriter):
    if not table_fill_image_list:
        return
    """保存表格里的图片，图片路径 save_path：需要同时支持s3和本地,
    图片存放在save_path下，文件名是:
    {page_num}_{bbox[0]}_{bbox[1]}_{bbox[2]}_{bbox[3]}.png , bbox内数字取整。"""

    if not image_writer:
        return

    def return_path(path_type):
        return f"{path_type}/{page_img_md5}"

    try:
        for layout_det in layout_dets:
            if layout_det['category_id'] != CategoryId.TableBody or not layout_det.get('html'):
                continue
            for fill_image in table_fill_image_list:
                if fill_image['uuid'] not in layout_det['html']:
                    continue
                bbox = fill_image['bbox']
                pil_image = fill_image['pil_image']
                # 拼接文件名
                filename = f"{page_num}_{int(bbox[0])}_{int(bbox[1])}_{int(bbox[2])}_{int(bbox[3])}"

                # 老版本返回不带bucket的路径
                img_path = f"{return_path}_{filename}" if return_path is not None else None

                # 新版本生成平铺路径
                img_hash256_path = f"{str_sha256(img_path)}.png"
                # img_hash256_path = f'{img_path}.png'
                img_bytes = image_to_bytes(pil_image, image_format="PNG")
                image_writer.write(img_hash256_path, img_bytes)

                image_dir = str(os.path.basename(image_writer._parent_dir))
                image_path = f"{image_dir}/{img_hash256_path}"
                format_image = '<img src="{}" alt="Image" />'.format(image_path)

                layout_det['html'] = layout_det['html'].replace(fill_image['uuid'], format_image)
    except Exception as e:
        logger.exception(e)
