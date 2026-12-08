"""Single-table TATR ONNX adapter; runtime requires no torch/transformers."""
from copy import deepcopy
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from ...cross_cell import reread_cross_cell
from ...inference_engine.base import get_engine
from ...utils.typings import EngineType
from . import structure

LABELS = ("table", "table column", "table row", "table column header",
          "table projected row header", "table spanning cell", "no object")
THRESHOLDS = {label: .5 for label in LABELS}
THRESHOLDS["no object"] = 10


def preprocess(image):
    """Microsoft src/inference.py structure_transform: max 1000, PIL bicubic."""
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
        raise ValueError("Table Transformer requires a nonempty HWC BGR image")
    height, width = image.shape[:2]
    scale = 1000 / max(width, height)
    rgb = Image.fromarray(np.ascontiguousarray(image[:, :, ::-1])).resize(
        (max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.BICUBIC)
    pixels = np.asarray(rgb, dtype=np.float32) / 255
    pixels = (pixels - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])


def ocr_to_tokens(ocr):
    if ocr is None:
        return []
    boxes, texts, scores = ocr
    if not len(boxes) == len(texts) == len(scores):
        raise ValueError("Table Transformer OCR boxes/texts/scores length mismatch")
    tokens = []
    for idx, (box, text, score) in enumerate(zip(boxes, texts, scores)):
        points = np.asarray(box, dtype=np.float32).reshape(-1, 2)
        if not np.isfinite(points).all():
            continue
        x0, y0 = points.min(axis=0)
        x1, y1 = points.max(axis=0)
        if x1 > x0 and y1 > y0:
            tokens.append(dict(bbox=[float(x0), float(y0), float(x1), float(y1)], text=str(text),
                               block_num=0, line_num=idx, span_num=0, confidence=score))
    return tokens


def cells_to_result(cells, image_size, token_cells=None):
    table = ET.Element("table")
    # Rows fully occupied by rowspan still need a <tr>; otherwise the following
    # row shifts upward and HTML disagrees with the returned logical coordinates.
    rows = {r: ET.SubElement(table, "tr")
            for r in range(max((max(c["row_nums"]) for c in cells), default=-1)+1)}
    boxes, logic = [], []
    assignments = {}
    for cell in sorted(cells, key=lambda c: (min(c["row_nums"]), min(c["column_nums"]))):
        r0, r1 = min(cell["row_nums"]), max(cell["row_nums"])
        c0, c1 = min(cell["column_nums"]), max(cell["column_nums"])
        attrs = {}
        if r1 > r0:
            attrs["rowspan"] = str(r1-r0+1)
        if c1 > c0:
            attrs["colspan"] = str(c1-c0+1)
        node = ET.SubElement(rows[r0], "th" if cell.get("column header") else "td", attrs)
        node.text = cell.get("cell text", "")
        if token_cells is not None:
            for span in cell.get("spans", ()):
                assignments.setdefault(span["line_num"], []).append(len(boxes))
        boxes.append(np.clip(cell["bbox"], [0, 0, 0, 0], [*image_size, *image_size]))
        logic.append([r0, r1, c0, c1])
    if token_cells is not None:
        token_cells.append(assignments)
    return (ET.tostring(table, encoding="unicode", short_empty_elements=False),
            np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
            np.asarray(logic, dtype=np.int64).reshape(-1, 4))


def outputs_to_objects(logits, boxes, image_size):
    logits, boxes = np.asarray(logits), np.asarray(boxes)
    if logits.shape != (1, 125, 7) or boxes.shape != (1, 125, 4):
        raise ValueError(f"Unexpected Table Transformer output shapes: {logits.shape}, {boxes.shape}")
    if not np.isfinite(logits).all() or not np.isfinite(boxes).all():
        raise ValueError("Table Transformer outputs contain nonfinite values")
    probs = np.exp(logits[0] - logits[0].max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    labels, scores = probs.argmax(axis=-1), probs.max(axis=-1)
    xy0, xy1 = boxes[0, :, :2] - boxes[0, :, 2:]/2, boxes[0, :, :2] + boxes[0, :, 2:]/2
    xyxy = np.concatenate((xy0, xy1), axis=-1) * np.array([*image_size, *image_size], np.float32)
    # Match upstream inference: skip no-object; individual structure thresholds
    # are applied by its refinement functions, not globally here.
    return [dict(label=LABELS[label], score=float(score), bbox=box.tolist())
            for label, score, box in zip(labels, scores, xyxy) if LABELS[label] != "no object"]


def decode(logits, boxes, image_size, tokens, token_cells=None, *,
           image=None, cross_cell_ocr=None, protected_from=None):
    objects = outputs_to_objects(logits, boxes, image_size)
    tables = [obj for obj in objects
              if obj["label"] == "table" and obj["score"] >= THRESHOLDS["table"]]
    if not tables:
        return cells_to_result([], image_size, token_cells)
    # The caller supplies one table crop; preserve the largest predicted table.
    table = max(tables, key=lambda t: max(0, t["bbox"][2]-t["bbox"][0]) * max(0, t["bbox"][3]-t["bbox"][1]))
    selected = [obj for obj in objects if obj["label"] != "table"] + [table]
    structures = structure.objects_to_structures(deepcopy(selected), deepcopy(tokens), THRESHOLDS)
    if not structures or not structures[0]["rows"] or not structures[0]["columns"]:
        return cells_to_result([], image_size, token_cells)
    from ....fallback import _NUMERIC_CELL
    def is_numeric(text):
        return bool(_NUMERIC_CELL.fullmatch(text.strip()))

    grid = structures[0]
    structure.restore_missing_numeric_rows(grid, tokens, is_numeric)
    repaired_grid = deepcopy(grid)
    added = structure.restore_missing_numeric_columns(repaired_grid, tokens, is_numeric)
    row_boxes = [r['bbox'][:] for r in grid['rows']] if cross_cell_ocr is not None else []
    columns = grid['columns'] if cross_cell_ocr is not None else []
    col_boxes = [c['bbox'][:] for c in columns]
    repaired_cols = [c['bbox'][:] for c in repaired_grid['columns']] if added and cross_cell_ocr is not None else []
    cells, _ = structure.structure_to_cells(grid, deepcopy(tokens), compute_confidence=False)
    if added:
        repaired, _ = structure.structure_to_cells(repaired_grid, deepcopy(tokens), compute_confidence=False)
        assigned = {span['line_num'] for cell in cells for span in cell['spans']}
        retained = {span['line_num'] for cell in repaired for span in cell['spans']}
        # 跨列格可能早已包含空档里的文字。只有新列确实恢复了多行未归属数值，
        # 且没有挤掉原候选里的文字，才提交网格修复。
        if assigned <= retained and all(
            sum(cell['column_nums'] == [col] and len(cell['row_nums']) == 1
                and any(span['line_num'] not in assigned and is_numeric(span['text'])
                        for span in cell['spans']) for cell in repaired)
            >= max(3, .25 * len(grid['rows'])) for col in added
        ):
            cells = repaired
            col_boxes = repaired_cols
    if cross_cell_ocr is not None:
        _reread_cells(image, row_boxes, col_boxes, cells, tokens, cross_cell_ocr, protected_from)
    return cells_to_result(cells, image_size, token_cells)


def _reread_cells(image, rows, columns, cells, tokens, ocr_engine, protected_from):
    # The emitted boxes expand to include assigned text. Use the logical grid
    # from before that expansion to avoid rereading the original long span.
    logic = [(min(c['row_nums']), max(c['row_nums']), min(c['column_nums']), max(c['column_nums']))
             for c in cells]
    rects = [(columns[c0][0], rows[r0][1], columns[c1][2], rows[r1][3])
             for r0, r1, c0, c1 in logic]
    token_index = {token['line_num']: i for i, token in enumerate(tokens)}
    owners = {}
    for cell, data in enumerate(cells):
        for span in data['spans']:
            owners.setdefault(token_index[span['line_num']], []).append(cell)
    protected = sum(token['line_num'] >= protected_from for token in tokens) if protected_from is not None else 0
    verified = reread_cross_cell(image, rects, logic, [t['bbox'] for t in tokens],
                                [t['text'] for t in tokens], owners, ocr_engine,
                                protected_token_count=protected)
    for i, group in verified.items():
        for cell, (box, text, score) in group.items():
            cells[cell]['cell text'] = text
            cells[cell]['spans'] = [dict(tokens[i], bbox=box, text=text, confidence=score)]


class TableTransformerRecognition:
    def __init__(self, cfg):
        cfg = dict(cfg)
        cfg["engine_type"] = cfg.get("engine_type") or EngineType.ONNXRUNTIME
        if isinstance(cfg["engine_type"], str):
            cfg["engine_type"] = EngineType(cfg["engine_type"])
        if cfg["engine_type"] != EngineType.ONNXRUNTIME:
            raise ValueError("Table Transformer currently supports ONNXRUNTIME only")
        self.session = get_engine(cfg["engine_type"])(cfg)
        if self.session.get_output_names() != ["logits", "pred_boxes"]:
            raise ValueError("Use scripts/export_table_transformer.py to export the Table Transformer model")

    def __call__(self, images, ocr_results, *, token_cells=None,
                 cross_cell_ocr=None, protected_token_count=0):
        if len(images) != len(ocr_results):
            raise ValueError("Table Transformer image/OCR batch length mismatch")
        htmls, boxes, logic = [], [], []
        for image, ocr in zip(images, ocr_results):
            protected_from = (max(0, len(ocr[1]) - protected_token_count)
                              if ocr is not None and protected_token_count else None)
            result = decode(*self.session(preprocess(image)), (image.shape[1], image.shape[0]),
                            ocr_to_tokens(ocr), token_cells, image=image, cross_cell_ocr=cross_cell_ocr,
                            protected_from=protected_from)
            htmls.append(result[0])
            boxes.append(result[1])
            logic.append(result[2])
        return htmls, boxes, logic
