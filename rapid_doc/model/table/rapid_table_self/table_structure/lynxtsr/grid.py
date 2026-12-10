"""LynxTSR cell geometry and text ordering, adapted from upstream table.py."""
import numpy as np

from . import glue


def build_cells(grid, row_edges, column_edges, tokens):
    nr, nc = grid.shape
    owner = np.full((nr, nc), -1, dtype=np.int32)
    cells = []

    def add(r, c, r1, c1):
        owner[r:r1, c:c1] = len(cells)
        cells.append({
            "row_nums": range(r, r1),
            "column_nums": range(c, c1),
            "bbox": [column_edges[c], row_edges[r], column_edges[c1], row_edges[r1]],
            "spans": [],
        })

    for r, c in np.argwhere(grid == glue.START):
        if owner[r, c] >= 0:
            continue
        c1, r1 = c + 1, r + 1
        while c1 < nc and grid[r, c1] == glue.LEFT and owner[r, c1] < 0:
            c1 += 1
        while (r1 < nr and grid[r1, c] == glue.UP
               and not (owner[r1, c:c1] >= 0).any()
               and not (grid[r1, c:c1] == glue.START).any()):
            r1 += 1
        add(r, c, r1, c1)

    for r, c in np.argwhere(owner < 0):
        add(r, c, r + 1, c + 1)

    inner_rows = np.asarray(row_edges[1:-1])
    inner_columns = np.asarray(column_edges[1:-1])
    for token in tokens:
        x0, y0, x1, y1 = token["bbox"]
        r = np.searchsorted(inner_rows, (y0 + y1) / 2, side="right")
        c = np.searchsorted(inner_columns, (x0 + x1) / 2, side="right")
        cells[owner[r, c]]["spans"].append(token)

    for cell in cells:
        cell["cell text"] = order_text(cell["spans"])
    return cells


def order_text(spans):
    words = []
    for span in spans:
        x0, y0, _, y1 = span["bbox"]
        words.append(((y0 + y1) / 2, x0, abs(y1 - y0), span["text"]))
    lines = []
    current = []
    top, height = 0.0, 0.0
    for cy, x0, h, text in sorted(words):
        if current and cy - top > 0.5 * max(height, h, 1e-6):
            lines.append(current)
            current = []
        if not current:
            top, height = cy, h
        current.append((x0, text))
    if current:
        lines.append(current)
    return " ".join(" ".join(text for _, text in sorted(line)) for line in lines)
