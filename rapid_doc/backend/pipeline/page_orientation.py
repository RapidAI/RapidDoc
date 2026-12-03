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
