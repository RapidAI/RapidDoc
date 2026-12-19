import math
from concurrent.futures import ThreadPoolExecutor

from loguru import logger

from .pdf_image_tools import cut_image


def cut_image_batch(spans, originals, extract, threshold, page, digest, index, writer, scale):
    """Encode two independent crops at a time. Preserve serial writer order."""
    def encode(span, target):
        cut_image_and_table(span, originals, extract, threshold, page, digest, index, target, scale)

    if len(spans) < 2 or not writer or extract:
        for span in spans:
            encode(span, writer)
        return

    class Buffer:
        def write(self, path, data):
            self.result = path, data

    def buffered(span):
        buf = Buffer()
        encode(span, buf)
        return getattr(buf, "result", None)

    with ThreadPoolExecutor(max_workers=2) as pool:
        for offset in range(0, len(spans), 2):
            for result in pool.map(buffered, spans[offset:offset + 2]):
                if result is not None:
                    writer.write(*result)


def cut_image_and_table(span, ori_image_list, extract_original_image, extract_original_image_iou_thresh, page_pil_img, page_img_md5, page_id, image_writer, scale=2):

    def return_path(path_type):
        return f"{path_type}/{page_img_md5}"

    span_type = span["type"]

    bbox = span["bbox"]
    context = f"page={page_id}, type={span_type}, bbox={bbox}"
    if not image_writer:
        span["image_path"] = ""
    elif not check_img_bbox(bbox):
        logger.warning(f"PDF visual asset has invalid crop geometry: {context}")
        span["image_path"] = ""
    else:
        try:
            span["image_path"] = cut_image(
                span, ori_image_list, extract_original_image, extract_original_image_iou_thresh,
                page_id, page_pil_img, return_path=return_path(span_type),
                image_writer=image_writer, scale=scale,
            )
        except Exception as exc:
            raise ValueError(f"PDF visual asset generation failed: {context}: {exc}") from exc

    return span


def check_img_bbox(bbox) -> bool:
    return (
        len(bbox) == 4
        and all(math.isfinite(value) for value in bbox)
        and bbox[0] < bbox[2]
        and bbox[1] < bbox[3]
    )
