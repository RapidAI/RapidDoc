import numpy as np
from PIL import Image


def upright_page(image, page, turns):
    transpose = {
        1: Image.Transpose.ROTATE_90,
        2: Image.Transpose.ROTATE_180,
        3: Image.Transpose.ROTATE_270,
    }
    return image.transpose(transpose[turns]), {
        **page,
        "size": page["size"][::-1] if turns % 2 else page["size"],
        # Source embedded-image bounds use the original orientation.
        "ori_image_list": [],
    }


def rectified_page(image, page, rectify_info, scale):
    """使用 V4 矫正后的整页 RGB 图构造临时 PIL 图像与逻辑页尺寸。"""
    np_img = rectify_info["img"]
    new_h, new_w = np_img.shape[:2]
    scale_ratio = float(rectify_info.get("scale_ratio", 1.0))
    new_scale = float(scale) * scale_ratio
    pil_img = Image.fromarray(np_img)
    return pil_img, {
        **page,
        "size": [round(new_w / new_scale), round(new_h / new_scale)],
        "ori_image_list": [],
    }, new_scale


def _homography_point_restorer(original_size, matrix, orig_scale, rect_scale):
    width, height = map(float, original_size)
    inv_pixel = np.linalg.inv(np.asarray(matrix, dtype=np.float64))
    # 页面逻辑坐标 -> 矫正像素 -> 原图像素 -> 原始页面逻辑坐标
    to_rect_px = np.diag([float(rect_scale), float(rect_scale), 1.0])
    from_orig_px = np.diag([1.0 / float(orig_scale), 1.0 / float(orig_scale), 1.0])
    inv_page = from_orig_px @ inv_pixel @ to_rect_px

    def restore(x, y):
        vec = inv_page @ np.array([float(x), float(y), 1.0], dtype=np.float64)
        denom = vec[2] if abs(vec[2]) > 1e-9 else 1.0
        rx = min(max(float(vec[0] / denom), 0.0), width)
        ry = min(max(float(vec[1] / denom), 0.0), height)
        return [rx, ry]

    return restore


def restore_rectified_coordinates(page, original_size, matrix, orig_scale, rect_scale):
    restore = _homography_point_restorer(original_size, matrix, orig_scale, rect_scale)
    seen = set()

    def visit(node):
        if isinstance(node, list):
            for child in node:
                visit(child)
        elif isinstance(node, dict) and id(node) not in seen:
            seen.add(id(node))
            for key in ("bbox", "bbox_fs"):
                if (box := node.get(key)) is not None and len(box) == 4:
                    corners = [
                        restore(box[0], box[1]),
                        restore(box[2], box[1]),
                        restore(box[2], box[3]),
                        restore(box[0], box[3]),
                    ]
                    xs = [p[0] for p in corners]
                    ys = [p[1] for p in corners]
                    node[key] = [min(xs), min(ys), max(xs), max(ys)]
            if node.get("polygon_points"):
                node["polygon_points"] = [restore(x, y) for x, y in node["polygon_points"]]
            for child in node.values():
                visit(child)

    visit(page)
    page["page_size"] = list(original_size)


def _point_restorer(original_size, turns):
    width, height = original_size

    def restore(x, y):
        if turns == 1:
            return [width - y, x]
        if turns == 2:
            return [width - x, height - y]
        return [y, height - x]

    return restore


def restore_model_coordinates(model_page):
    info = model_page["page_info"]
    if not (turns := info.pop("_layout_quarter_turns", 0)):
        return
    restore = _point_restorer((info["width"], info["height"]), turns)
    for item in model_page["layout_dets"]:
        poly = item["poly"]
        xs, ys = zip(*(restore(x, y) for x, y in zip(poly[::2], poly[1::2])))
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        item["poly"] = [x0, y0, x1, y0, x1, y1, x0, y1]
        if item.get("polygon_points"):
            item["polygon_points"] = [restore(x, y) for x, y in item["polygon_points"]]


def restore_page_coordinates(page, original_size, turns):
    restore = _point_restorer(original_size, turns)
    seen = set()

    def visit(node):
        if isinstance(node, list):
            for child in node:
                visit(child)
        elif isinstance(node, dict) and id(node) not in seen:
            # Preprocessed and paragraph blocks may share lines and spans.
            seen.add(id(node))
            for key in ("bbox", "bbox_fs"):
                if (box := node.get(key)) is not None and len(box) == 4:
                    x0, y0 = restore(*box[:2])
                    x1, y1 = restore(*box[2:])
                    node[key] = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
            if node.get("polygon_points"):
                node["polygon_points"] = [restore(x, y) for x, y in node["polygon_points"]]
            for child in node.values():
                visit(child)

    visit(page)
    page["page_size"] = list(original_size)
