import numpy as np
from shapely import Polygon, make_valid

from ...utils.typings import PP_DOCLAYOUTV2_layout_merge_bboxes_mode, RapidLayoutOutput


def page_quarter_turns(warp):
    roll, confidence = warp[:2]
    if not np.isfinite([roll, confidence]).all() or not 0.9 <= confidence <= 1:
        return 0
    return -round(float(roll) / 90) % 4


class LayoutCalibration:
    """Compare the actual page decisions, including reading order, after NMS."""

    def __init__(self, threshold, shape_mode):
        self.threshold = threshold
        self.shape_mode = shape_mode
        self.cache_key = ("layout-v4-decoded-1", threshold, shape_mode)

    def __call__(self, session, feed, cpu, gpu):
        if len(cpu) != 6 or len(gpu) != 6:
            return False
        for a, b in zip(cpu, gpu):
            if (a.shape != b.shape or a.dtype != b.dtype
                    or not np.isfinite(a).all() or not np.isfinite(b).all()):
                return False
        if any(page_quarter_turns(a) != page_quarter_turns(b) for a, b in zip(cpu[5], gpu[5])):
            return False
        labels = session.get_modelmeta().custom_metadata_map["character"].splitlines()
        # Only the original page dimensions are needed by the decoder.
        sizes = np.rint(feed["im_shape"] / feed["scale_factor"]).astype(int)
        images = [np.broadcast_to(np.uint8(0), (h, w)) for h, w in sizes]
        left, right = (decode_v4(out, images, labels, self.threshold, self.shape_mode)
                       for out in (cpu, gpu))
        for a, b in zip(left, right):
            if (a.boxes != b.boxes or a.class_names != b.class_names
                    or not np.allclose(a.scores, b.scores, rtol=0, atol=1e-3)
                    or not np.allclose(a.polygon_points or [], b.polygon_points or [],
                                       rtol=0, atol=0.1)):
                return False
        return True if any(page.boxes for page in left) else None


def _remove_cycles(edges):
    # Remove the weakest successor edge from each cycle, as in PaddleX.
    while True:
        state = [0] * len(edges)
        path = []

        def visit(node):
            state[node] = 1
            path.append(node)
            for target in edges[node]:
                if state[target] == 1:
                    cycle = path[path.index(target):]
                    return list(zip(cycle, cycle[1:] + [target]))
                if state[target] == 0 and (cycle := visit(target)):
                    return cycle
            path.pop()
            state[node] = 2
            return None

        for node in range(len(edges)):
            if state[node] == 0 and (cycle := visit(node)):
                source, target = min(cycle, key=lambda edge: edges[edge[0]][edge[1]])
                del edges[source][target]
                break
        else:
            return


def _reading_order(query_ids, relative, successor):
    # PaddleX S2R: decode unique queries, then map ranks back to detection rows.
    queries, inverse = np.unique(query_ids, return_inverse=True)
    indices = np.ix_(queries, queries)
    pairwise = relative[indices]
    weights = np.exp(-np.abs(pairwise))
    scores = np.where(pairwise >= 0, 1.0, weights) / (1.0 + weights)
    np.fill_diagonal(scores, 0.0)
    direct = successor[indices]
    edges = [
        {int(j): row[j] for j in np.flatnonzero(row > 0) if j != i}
        for i, row in enumerate(direct)
    ]
    _remove_cycles(edges)

    votes = scores.sum(axis=0)
    parents = list(range(len(queries)))
    indegree = [0] * len(queries)

    def root(node):
        while parents[node] != node:
            node = parents[node]
        return node

    for source, outgoing in enumerate(edges):
        for target in outgoing:
            parents[root(source)] = root(target)
            indegree[target] += 1
    components = {}
    for node in range(len(queries)):
        components.setdefault(root(node), []).append(node)

    order = []
    for nodes in sorted(components.values(), key=lambda nodes: votes[nodes].mean()):
        ready = [node for node in nodes if indegree[node] == 0]
        while ready:
            best = max(ready, key=lambda node: (sum(float(scores[node, j]) for j in ready), -node))
            ready.remove(best)
            order.append(best)
            for target in edges[best]:
                indegree[target] -= 1
                if indegree[target] == 0:
                    ready.append(target)
    return np.argsort(order)[inverse]


def _has_two_column_children(parent, children, page_width, page_height):
    x0, y0, x1, y1 = parent
    width, height = x1 - x0, y1 - y0
    # A short line with a wide space can also contain disjoint detections.
    if width < .55 * page_width or height < .35 * page_height or height < .6 * width:
        return False

    area = width * height
    nested = []
    for left, top, right, bottom in children:
        child_area = (right - left) * (bottom - top)
        if not 0 < child_area < .65 * area:
            continue
        clipped = max(left, x0), max(top, y0), min(right, x1), min(bottom, y1)
        l, t, r, b = clipped
        if r > l and b > t and (r - l) * (b - t) >= .95 * child_area:
            nested.append(clipped)
    if len(nested) < 2:
        return False

    # Check the two sides independently so that one full-height box cannot
    # justify dropping text in a small or poorly covered opposite column.
    nested.sort()
    for index in range(1, len(nested)):
        columns = nested[:index], nested[index:]
        if columns[1][0][0] - max(box[2] for box in columns[0]) < .018 * width:
            continue
        for column in columns:
            left, top = min(box[0] for box in column), min(box[1] for box in column)
            right, bottom = max(box[2] for box in column), max(box[3] for box in column)
            column_width = right - left
            # Count only the vertical union of children wide enough to
            # represent this column. Overlapping detections count once.
            intervals = sorted((t, b) for l, t, r, b in column if r - l >= .8 * column_width)
            covered = 0.
            end = top
            for start, stop in intervals:
                covered += max(0., stop - max(start, end))
                end = max(end, stop)
            if (column_width < .25 * width or top > y0 + .06 * height
                    or bottom < y1 - .06 * height or covered < .85 * height):
                break
        else:
            return True
    return False


def _decode_page(rows, queries, relative, successor, image, labels, threshold, shape_mode):
    height, width = image.shape[:2]
    category = rows[:, 0]
    valid = np.isfinite(rows).all(axis=1) & (category >= 0) & (category < len(labels))
    valid &= category == np.floor(category)
    # Preserve NumPy scalar promotion at confidence thresholds across versions.
    keep = [
        i for i in np.flatnonzero(valid)
        if rows[i, 1] > (threshold.get(int(category[i]), 0.5) if isinstance(threshold, dict) else threshold)
    ]
    if not keep:
        return RapidLayoutOutput(img=image, boxes=[], class_names=[], scores=[], orders=[])

    rows = rows[keep]
    ranks = _reading_order(queries[keep], relative, successor)
    classes = rows[:, 0].astype(int)
    quads = rows[:, 2:].reshape(-1, 4, 2)
    polygons = [make_valid(Polygon(quad)) for quad in quads]
    areas = [polygon.area for polygon in polygons]
    bounds = [polygon.bounds for polygon in polygons]
    intersections = {}

    def intersection(i, j):
        x0, y0, x1, y1 = bounds[i]
        u0, v0, u1, v1 = bounds[j]
        if x1 <= u0 or u1 <= x0 or y1 <= v0 or v1 <= y0:
            return 0.0
        key = (min(i, j), max(i, j))
        if key not in intersections:
            intersections[key] = polygons[i].intersection(polygons[j]).area
        return intersections[key]

    selected = []
    for i in sorted(range(len(rows)), key=lambda i: (rows[i, 1], i), reverse=True):
        if any(
            (overlap := intersection(i, j)) >=
            (0.6 if classes[i] == classes[j] else 0.98) * (areas[i] + areas[j] - overlap)
            for j in selected if areas[i] > 0 and areas[j] > 0
        ):
            continue
        selected.append(i)

    area_limit = width * height * (0.82 if width > height else 0.93)
    selected = [
        i for i in selected if labels[classes[i]] != "image" or areas[i] <= area_limit
    ] or selected
    large = [i for i in selected if PP_DOCLAYOUTV2_layout_merge_bboxes_mode.get(classes[i]) == "large"]
    selected = [
        i for i in selected
        if areas[i] > 0 and not any(i != j and intersection(i, j) >= 0.9 * areas[i] for j in large)
    ]
    selected = [
        i for i in selected
        if labels[classes[i]] not in ("content", "text")
        or not _has_two_column_children(
            bounds[i], (bounds[j] for j in selected if j != i and classes[j] == classes[i]),
            width, height,
        )
    ]
    selected.sort(key=lambda i: (ranks[i], -rows[i, 1], i))

    boxes, points, names, scores = [], [], [], []
    chosen = quads[selected]
    lower = np.clip(np.rint(chosen.min(axis=1)), [0, 0], [width, height])
    upper = np.clip(np.rint(chosen.max(axis=1)), [0, 0], [width, height])
    if shape_mode != "rect":
        clipped = np.clip(chosen, [0, 0], [width, height])
    for pos, i in enumerate(selected):
        x0, y0 = lower[pos]
        x1, y1 = upper[pos]
        if x0 >= x1 or y0 >= y1:
            continue
        boxes.append([x0, y0, x1, y1])
        if shape_mode != "rect":
            points.append(clipped[pos].tolist())
        names.append(labels[classes[i]])
        scores.append(float(rows[i, 1]))
    return RapidLayoutOutput(
        img=image, boxes=boxes, polygon_points=None if shape_mode == "rect" else points,
        class_names=names, scores=scores, orders=list(range(len(boxes))),
    )


def decode_v4(outputs, images, labels, threshold, shape_mode):
    if len(outputs) != 6:
        raise ValueError("PP-DocLayoutV4 requires six ONNX outputs")
    rows, counts, queries, relative, successor, warp = outputs
    batch = len(images)
    if (
        rows.ndim != 2 or rows.shape[1] != 10 or counts.shape != (batch,)
        or queries.ndim != 2 or queries.shape[0] != batch
        or relative.shape != (batch, queries.shape[1], queries.shape[1])
        or successor.shape != relative.shape or warp.shape != (batch, 5) or sum(counts) != len(rows)
        or np.any(counts < 0) or np.any(counts > queries.shape[1])
        or np.any(queries < 0) or np.any(queries >= queries.shape[1])
    ):
        raise ValueError("Invalid PP-DocLayoutV4 ONNX output dimensions or query indices")

    results = []
    start = 0
    for i, count in enumerate(counts):
        end = start + int(count)
        results.append(_decode_page(
            rows[start:end], queries[i, :count], relative[i], successor[i],
            images[i], labels, threshold, shape_mode,
        ))
        start = end
    return results


def decode_v4_projected(outputs, page_index, rectified_image, matrix, labels, threshold, shape_mode):
    """直接将第 page_index 页的 V4 原始四角点投影到矫正画布上解码，无需二次版面推理。"""
    from .rectify import project_v4_rows

    rows, counts, queries, relative, successor, _ = outputs
    start = int(sum(counts[:page_index]))
    count = int(counts[page_index])
    page_rows = rows[start : start + count]
    page_queries = queries[page_index, :count]
    projected_rows, keep = project_v4_rows(page_rows, matrix)
    if len(projected_rows) == 0:
        return RapidLayoutOutput(img=rectified_image, boxes=[], class_names=[], scores=[], orders=[])
    return _decode_page(
        projected_rows, page_queries[keep], relative[page_index], successor[page_index],
        rectified_image, labels, threshold, shape_mode,
    )
