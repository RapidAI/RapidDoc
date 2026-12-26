"""Group recognition crops by width to avoid excessive shared padding."""

import math


def batch_ranges(ratios, indices, batch_size, height=48, base_width=320):
    start = 0
    while start < len(indices):
        bucket = max(1, math.ceil(height * ratios[indices[start]] / base_width))
        end = start + 1
        while end < min(start + batch_size, len(indices)):
            other = max(1, math.ceil(height * ratios[indices[end]] / base_width))
            if other != bucket:
                break
            end += 1
        yield start, end
        start = end


def recognize_lines(
    recognizer, images, return_word_box, *, group_widths=False, progress=None
):
    """Share padding and decoding, retaining the two callers' batch boundaries."""
    import time
    import numpy as np

    widths = [image.shape[1] / float(image.shape[0]) for image in images]
    indices = np.argsort(np.array(widths))
    count = len(images)
    results = [None] * count
    batch = recognizer.rec_batch_num
    _, height, width = recognizer.rec_image_shape[:3]
    if group_widths:
        ranges = batch_ranges(widths, indices, batch, height, width)
    else:
        ranges = ((i, min(count, i + batch)) for i in range(0, count, batch))

    elapsed = 0.0
    from rapid_doc.model.common.image import resize_ocr_batch
    from rapid_doc.model.ocr.runtime.ch_ppocr_rec.main import TextRecognizer

    channels = recognizer.rec_image_shape[0]
    use_preallocated = (
        isinstance(recognizer, TextRecognizer)
        and type(recognizer).resize_norm_img is TextRecognizer.resize_norm_img
    )
    for start, end in ranges:
        order = indices[start:end]
        ratios = [widths[i] for i in order]
        max_ratio = max(width / height, *ratios)
        if use_preallocated:
            batch_width = int(height * max_ratio)
            tensor = resize_ocr_batch([images[i] for i in order], channels, height, batch_width)
        else:
            inputs = [recognizer.resize_norm_img(images[i], max_ratio) for i in order]
            tensor = np.stack(inputs).astype(np.float32, copy=False)
        tick = time.perf_counter()
        lines, words = recognizer.postprocess_op(
            recognizer.session(tensor),
            return_word_box,
            wh_ratio_list=ratios,
            max_wh_ratio=max_ratio,
        )
        for i, index in enumerate(order):
            results[index] = (lines[i], words[i] if return_word_box else None)
        elapsed += time.perf_counter() - tick
        if progress is not None:
            progress(end - start)

    lines, boxes = zip(*results)
    texts, scores = zip(*lines)
    return texts, scores, boxes, elapsed
