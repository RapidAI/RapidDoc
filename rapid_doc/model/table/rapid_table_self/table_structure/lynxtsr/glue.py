"""Everything that is not a network: the canvas, the row and column cuts, the cell boxes and the printer.

    picture -> 488 x 488 canvas -> [splitter] -> row cuts, column cuts -> cell boxes -> [merger] -> printer -> grid

A grid is a rows x columns array of OTSL classes: 0 = a cell starts here, 1 = this place belongs to the cell on its left,
2 = to the cell above, 3 = to both (inside a cell that spans rows and columns).
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right

import cv2
import numpy as np

CANVAS = 488.0          # the canvas is 488 x 488 pixels
POS = 244               # the splitter scores 244 positions along each axis
BAND = CANVAS / POS     # one position = 2 canvas pixels
MAX_CELLS = 64 * 40     # the merger reads up to 2,560 cells; a larger grid is returned unmerged
GAP_GUARD = 0.75        # an empty strip this wide (of the median column) is a real empty column
MOVE_WIDTH = 0.6        # an empty gap that can take a cut is this many text lines' heights wide at least
MOVE_MARGIN = 0.5       # and gives a column this much more text (in lines) than the strip that loses its cut
MOVE_POOR = 0.5         # a strip can lose its cut when at most this share of the lines have text in it
MOVES = 3               # at most this many cuts move
DRAWN_STEP = 16         # grey levels a line drawn on the page stands out by
DRAWN_SHARE = 0.5       # and on at least this share of the picture's rows

START, LEFT, UP, CROSS = 0, 1, 2, 3
TOKENS = {START: "<fcel>", LEFT: "<lcel>", UP: "<ucel>", CROSS: "<xcel>"}


# ---- the canvas ------------------------------------------------------------------------------------------------------
def canvas_into(im: np.ndarray, dst: np.ndarray) -> tuple[int, int]:
    """Write the picture (BGR, uint8) into `dst`, a 488 x 488 x 3 buffer: scaled to fit, top left, black elsewhere.

    Returns the number of splitter positions the picture covers, down and across."""
    r = CANVAS / max(im.shape[:2])
    w, h = max(1, int(im.shape[1] * r)), max(1, int(im.shape[0] * r))
    dst.fill(0)
    cv2.resize(im, (w, h), dst=dst[:h, :w])
    return min(POS, int(h / BAND) + 1), min(POS, int(w / BAND) + 1)


# ---- the splitter's scores -> cuts -----------------------------------------------------------------------------------
def row_cuts(scores: np.ndarray) -> list[int]:
    """One cut per run of positive score, at the run's highest score."""
    pos = np.flatnonzero(scores > 0)
    if len(pos) == 0:
        return []
    brk = np.flatnonzero(np.diff(pos) != 1)
    start = np.concatenate(([pos[0]], pos[brk + 1])).tolist()
    end = np.concatenate((pos[brk], [pos[-1]])).tolist()
    return [int(s + np.argmax(scores[s:e + 1])) for s, e in zip(start, end)]


def text_map(canvas: np.ndarray, size: tuple[int, int]):
    """What the column rule reads from the picture itself: the pixel columns that hold text, the text lines and their height.
    It needs no network output, so the reader makes it while the splitter runs."""
    r = CANVAS / max(size)
    w, h = max(1, int(size[1] * r)), max(1, int(size[0] * r))
    grey = cv2.cvtColor(canvas[:h, :w], cv2.COLOR_BGR2GRAY)
    return (_text_columns(grey), *_text_lines(grey), canvas[:h, :w])


def column_cuts(scores: np.ndarray, covered: int, count: int, text) -> list[int]:
    """The column rule.

    scores   the splitter's column scores
    covered  the number of positions the picture covers
    count    the column-count head's answer
    text     the picture's text_map

    The candidates are the runs of positive score, taken by their peak, then the other local peaks by score (used when the
    runs are fewer than the count asks for). A candidate is kept only if text lies between it and its nearest kept
    neighbour on each side, so two cuts never land in one white gap; an empty strip of at least GAP_GUARD of the median
    column width is a real empty column and keeps its cut. Text is looked for on the canvas: grey, ink = the minority
    side of Otsu's split, pixel rows that are ink over half the width left out (ruling lines, filled bands). A pixel
    column holds text with one ink pixel or more; two cuts have text between them with two such columns or more."""
    n = min(covered, len(scores))
    sc = scores[:n]
    peaks = (np.flatnonzero((sc[1:-1] >= sc[:-2]) & (sc[1:-1] > sc[2:])) + 1) if n >= 3 else np.zeros(0, np.int64)
    need = max(min(max(int(count), 1), len(peaks) + 1) - 1, 0)
    if need == 0:
        return []
    # the runs of positive score within positions 1 .. n - 2, strongest peak first
    step = np.diff(np.concatenate(([0], (sc[1:n - 1] > 0).astype(np.int8), [0])))
    ends = zip((np.flatnonzero(step == 1) + 1).tolist(), np.flatnonzero(step == -1).tolist())
    runs = [(a, e, a + int(np.argmax(sc[a:e + 1]))) for a, e in ends]
    runs.sort(key=lambda x: -sc[x[2]])
    order = peaks[np.argsort(-sc[peaks], kind="stable")].tolist()
    # one cut per run and no text test: gives the column widths, and the answer when there is nothing to test
    used = runs[:need]
    base = [b for _, _, b in used]
    if len(base) < need:
        for q in order:
            if len(base) >= need:
                break
            if q not in base and not any(a <= q <= b for a, b, _ in used):
                base.append(q)
    base = sorted(base)
    has_text, lines, height, crop = text
    cuts = base
    if need > 1 and has_text is not None:
        cuts = _one_cut_per_gap(n, sc, runs, order, base, need, has_text)
    return _into_empty_gaps(sc, cuts, lines, height, crop)


def _one_cut_per_gap(n, sc, runs, order, base, need, has_text) -> list[int]:
    """The candidates in order, each kept only with text between it and its nearest kept neighbours."""
    cum = np.concatenate(([0], np.cumsum(has_text))).tolist()
    wide = GAP_GUARD * _median(np.diff([0] + base + [n]))

    def same_gap(a: int, b: int) -> bool:
        if a > b:
            a, b = b, a
        if b - a >= wide:
            return False
        x0, x1 = (a + 1) * 2, min(b * 2, len(has_text))
        return not (x1 > x0 and cum[x1] - cum[x0] >= 2)

    cuts: list[int] = []
    taken: list[tuple[int, int]] = []
    for q, run in [(b, (a, e)) for a, e, b in runs] + [(q, None) for q in order]:
        if len(cuts) >= need:
            break
        if q in cuts:
            continue
        if run is None and any(a <= q <= e for a, e in taken):
            continue
        left = max([c for c in cuts if c < q], default=None)
        right = min([c for c in cuts if c > q], default=None)
        if (left is not None and same_gap(left, q)) or (right is not None and same_gap(q, right)):
            continue
        cuts.append(q)
        if run is not None:
            taken.append(run)
    return sorted(cuts)


def _text_columns(grey: np.ndarray) -> np.ndarray | None:
    """1 for every canvas pixel column that holds text, 0 elsewhere; None when no column does."""
    _, ink = cv2.threshold(grey, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if cv2.countNonZero(ink) * 2 > ink.size:
        ink = 1 - ink
    drop = cv2.reduce(ink, 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel() * 2 >= ink.shape[1]
    n_drop = int(drop.sum())
    if n_drop == 0:
        col = cv2.reduce(ink, 0, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel()
    elif n_drop * 2 <= len(drop):
        col = cv2.reduce(ink, 0, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel() - ink[drop].sum(0, dtype=np.int32)
    else:
        col = ink[~drop].sum(0, dtype=np.int32)
    has = (col >= 1).astype(np.int32)
    return has if int(has.sum()) else None


def _median(v):
    s = np.sort(v)
    return 0.5 * (float(s[(len(s) - 1) // 2]) + float(s[len(s) // 2]))


def _text_lines(grey):
    """The text lines of the picture: lines x width, 1 where the line has text (word spaces filled), and the line height in pixels."""
    h, w = grey.shape
    k = len(range(0, w, 3)) // 2
    back = np.partition(grey[:, ::3], k, axis=1)[:, k:k + 1]          # each pixel row's background = its median grey
    diff = cv2.subtract(np.maximum(grey, back), np.minimum(grey, back))
    t, ink = cv2.threshold(diff, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if t < 24:
        ink = cv2.threshold(diff, 24, 1, cv2.THRESH_BINARY)[1]
    if h >= 24:
        rule = cv2.reduce(ink, 0, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel() * 10 >= 7 * h
        if rule.any():
            ink[:, rule] = 0                                          # ruling lines down
    rows = np.zeros(h + 2, np.uint8)
    rows[1:-1] = ink.max(axis=1)
    st = np.flatnonzero(rows[1:] != rows[:-1])
    a, b = st[::2], st[1::2]
    keep = b - a >= 2
    a, b = a[keep], b[keep]
    if not len(a):
        return np.zeros((0, w), np.uint8), 8
    med = _median(b - a)
    if len(a) == 1 and med > 24:
        med = 8.0
    if int((b - a).max()) > 1.8 * med:                                     # touching lines: split evenly
        cut = []
        for p, q in zip(a.tolist(), b.tolist()):
            n = max(1, int(round((q - p) / max(med, 4.0)))) if (q - p) > 1.8 * med else 1
            e = np.linspace(p, q, n + 1).astype(int)
            cut += [(int(e[i]), int(e[i + 1])) for i in range(n) if e[i + 1] > e[i]]
        a, b = np.array([c[0] for c in cut]), np.array([c[1] for c in cut])
    occ = np.empty((len(a), w), np.uint8)
    for i, (p, q) in enumerate(zip(a.tolist(), b.tolist())):
        cv2.reduce(ink[p:q], 0, cv2.REDUCE_MAX, dst=occ[i:i + 1])
    hgt = _median(b - a)
    k = max(3, int(round(hgt * 0.8)) | 1)                             # fill letter and word spaces
    return cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((1, k), np.uint8)), hgt


def _supports(occ, cum, hgt, strips) -> list[float]:
    """How much text lies inside each strip (a, b) of pixel columns: per line the width of its word groups that begin and end
    inside, up to 1.5 line heights = 1. A group cut by an edge of the strip belongs to neither side. `cum` = the running sums of
    `occ` along each line."""
    width = occ.shape[1]
    lo = np.array([a for a, _ in strips])
    hi = np.array([b for _, b in strips])
    x = cum[:, hi] - cum[:, lo]                                       # lines x strips
    left = occ[:, np.maximum(lo - 1, 0)] & occ[:, np.minimum(lo, width - 1)]
    right = occ[:, np.maximum(hi - 1, 0)] & occ[:, np.minimum(hi, width - 1)]
    left[:, lo <= 0] = 0
    right[:, hi >= width] = 0
    for line, k in zip(*np.nonzero(left)):
        z = occ[line, lo[k]:hi[k]] == 0
        x[line, k] -= z.argmax() if z.any() else hi[k] - lo[k]
    for line, k in zip(*np.nonzero(right)):
        z = occ[line, lo[k]:hi[k]][::-1] == 0
        x[line, k] -= z.argmax() if z.any() else hi[k] - lo[k]
    out = np.minimum(np.maximum(x / (1.5 * hgt), 0), 1).sum(0)
    out[hi - lo < 2] = 0.0
    return out.tolist()


def _into_empty_gaps(scores, cuts, occ, hgt, crop) -> list[int]:
    """A cut that separates almost no text moves into a clean white gap that has none: the gap must give its new column clearly more
    text than the strip that loses the cut. A cut on a line drawn on the page stays. The number of columns never changes."""
    n = len(scores)
    cuts = sorted(cuts)
    lines, width = occ.shape
    if not cuts:
        return cuts
    if lines < 2:
        return cuts
    white = np.empty(width + 2, np.int8)
    white[0] = white[-1] = 0
    white[1:-1] = np.add.reduce(occ, axis=0, dtype=np.int32) <= 1     # one line may cross a gap: a spanning header, a section row
    st = np.flatnonzero(white[1:] != white[:-1]).tolist()             # starts and ends, in turn
    least = MOVE_WIDTH * hgt
    gaps = [(a, b) for a, b in zip(st[::2], st[1::2]) if a != 0 and b != width and b - a >= least]
    if not gaps:
        return cuts
    cum = np.zeros((lines, width + 1), np.int32)
    np.cumsum(occ, axis=1, out=cum[:, 1:])
    known: dict[int, bool] = {}

    def is_drawn(q: int) -> bool:
        if q not in known:
            known[q] = _drawn_at(crop, int(q * BAND + BAND / 2))
        return known[q]

    for _ in range(MOVES):
        px = [0] + [min(int(q * BAND + BAND), width) for q in cuts] + [width]
        inner = px[1:-1]
        free = [(a, b) for a, b in gaps if bisect_left(inner, a - 1) == bisect_right(inner, b + 1)]
        if not free:
            break
        sup = _supports(occ, cum, hgt, list(zip(px[:-1], px[1:])))
        order = sorted((s, i) for i, s in enumerate(sup) if s <= max(1.0, MOVE_POOR * lines))
        if not order:
            break
        at = [bisect_right(px, a) - 1 for a, _ in free]
        new = _supports(occ, cum, hgt, [(px[k], a) for k, (a, _) in zip(at, free)] + [(b, px[k + 1]) for k, (_, b) in zip(at, free)])
        best = None
        for f, (a, b) in enumerate(free):
            v = min(new[f], new[f + len(free)])
            if best is None or (v, b - a) > (best[0], best[2] - best[1]):
                best = (v, a, b, at[f])
        done = False
        for s, i in order:
            if best[0] < s + MOVE_MARGIN or i == best[3]:
                continue
            give = [c for c in (i - 1, i) if 0 <= c < len(cuts) and not is_drawn(cuts[c])]
            if not give:
                continue
            j = min(give, key=lambda c: scores[cuts[c]])
            qs = [q for q in range(max(int(np.ceil(best[1] / BAND)), 1), min(int(best[2] // BAND), n - 1)) if q not in cuts]
            if not qs:
                break
            cuts = sorted(cuts[:j] + cuts[j + 1:] + [max(qs, key=lambda v: scores[v])])
            done = True
            break
        if not done:
            break
    return cuts


def _drawn_at(crop, x: int) -> bool:
    """Is there a line drawn on the page at pixel column x of the canvas, or an edge between two background colours? On at least half of the rows a
    thin stripe must be darker or lighter than both its sides, or the colour must step, within 3 pixels of x."""
    h, w = crop.shape[:2]
    a, b = max(6, x - 3), min(w - 7, x + 3)
    if b < a:
        return False
    lo, hi = a - 6, b + 7
    p = crop[:, lo:hi].astype(np.int16)
    grey = p.mean(2)
    n = hi - lo
    hit = np.zeros((h, n), bool)
    for s in (2, 4):                                                  # a stripe up to about 4 pixels wide
        c, l, r = grey[:, s:n - s], grey[:, :n - 2 * s], grey[:, 2 * s:]
        hit[:, s:n - s] |= (np.minimum(l, r) - c > DRAWN_STEP) | (c - np.maximum(l, r) > DRAWN_STEP)
    near = hit.copy()
    near[:, 1:] |= hit[:, :-1]
    near[:, :-1] |= hit[:, 1:]
    if near[:, a - lo:b - lo + 1].mean(0).max() >= DRAWN_SHARE:
        return True
    cs = np.concatenate((np.zeros((h, 1, 3)), np.cumsum(p, 1, dtype=np.float64)), 1)
    for x_ in range(a - lo, b - lo + 1):                              # a step: the mean of 4 pixels on each side, 1 pixel skipped
        l = (cs[:, x_ - 1] - cs[:, x_ - 5]) / 4
        r = (cs[:, x_ + 6] - cs[:, x_ + 2]) / 4
        if (np.abs(l - r).max(1) > DRAWN_STEP).mean() >= DRAWN_SHARE:
            return True
    return False


def cell_boxes(xe: list[float], ye: list[float]) -> np.ndarray:
    """The cells' boxes (x0, y0, x1, y1) from the column and row edges: rows x columns x 4, float32."""
    xe_, ye_ = np.asarray(xe), np.asarray(ye)
    b = np.empty((len(ye_) - 1, len(xe_) - 1, 4), np.float32)
    b[..., 0] = xe_[:-1][None, :]
    b[..., 1] = ye_[:-1][:, None]
    b[..., 2] = xe_[1:][None, :]
    b[..., 3] = ye_[1:][:, None]
    return b


# ---- the printer: the merger's scores -> a legal grid ----------------------------------------------------------------
def legalize(grid: np.ndarray) -> np.ndarray:
    """Make a grid legal, in place. Only a place that is not a cell start can change, and it changes itself only."""
    rs, cs = np.nonzero(grid)
    for r, c in zip(rs.tolist(), cs.tolist()):
        v = grid[r, c]
        if r == 0 and v in (2, 3):
            grid[r, c] = 0 if v == 2 else (1 if c > 0 else 0)
        if c == 0 and grid[r, c] in (1, 3):
            grid[r, c] = 0 if grid[r, c] == 1 else (2 if r > 0 else 0)
        v = grid[r, c]
        if v == 3:
            up_ok = r > 0 and grid[r - 1, c] in (2, 3, 1)
            left_ok = c > 0 and grid[r, c - 1] in (1, 3, 2)
            if not (up_ok and left_ok):
                grid[r, c] = 2 if up_ok else (1 if left_ok else 0)
        elif v == 2 and r > 0 and grid[r - 1, c] == 1:
            grid[r, c] = 0
        elif v == 1 and c > 0 and grid[r, c - 1] == 2:
            grid[r, c] = 0
    return grid


def collapse(grid: np.ndarray) -> tuple[np.ndarray, list[int], list[int]]:
    """Drop the rows and columns no cell starts in. Returns the grid and the rows and columns it keeps."""
    rows, cols = np.arange(grid.shape[0]), np.arange(grid.shape[1])
    changed = True
    while changed and grid.shape[0] > 1 and grid.shape[1] > 1:
        changed = False
        kr = ~((grid == UP) | (grid == CROSS)).all(1)
        if kr.sum() < grid.shape[0] and kr.any():
            grid, rows, changed = grid[kr], rows[kr], True
        kc = ~((grid == LEFT) | (grid == CROSS)).all(0)
        if kc.sum() < grid.shape[1] and kc.any():
            grid, cols, changed = grid[:, kc], cols[kc], True
        if changed:
            grid = legalize(grid)
    return grid, rows.tolist(), cols.tolist()


def printer(
    scores: np.ndarray, row: np.ndarray, cell_threshold: float = 0.6, column_guard: float = 0.9, row_threshold: float = 0.5
) -> tuple[np.ndarray, list[int], list[int]]:
    """The merger's cell scores and row scores -> a legal grid, and the splitter's rows and columns it keeps."""
    lg = scores.astype(np.float32)
    join_row = 1.0 / (1.0 + np.exp(-row.astype(np.float32)))
    e = np.exp(lg - lg.max(-1, keepdims=True))
    pr = e / e.sum(-1, keepdims=True)
    join_left = pr[..., 1] + pr[..., 3]
    if cell_threshold > 0:
        weak = join_left < cell_threshold
        lg[..., 1][weak] = -1e9
        lg[..., 3][weak] = -1e9
    p = lg.argmax(-1).astype(np.int64)
    if row_threshold > 0:
        idx = np.flatnonzero(join_row.reshape(-1)[1:] >= row_threshold) + 1  # the rows that join the row above
        if len(idx):
            sub = p[idx]
            p[idx] = np.where((sub == LEFT) | (sub == CROSS), CROSS, UP)
    g = legalize(p)
    if column_guard > 0:
        # a column whose every cell joins left, but not surely enough, keeps its cells
        m = ((g == LEFT) | (g == CROSS)).all(0) & (join_left.min(0).astype(np.float64) < column_guard)
        m[0] = False
        cols = np.flatnonzero(m)
        if len(cols):
            sub = g[:, cols]
            sub[sub == LEFT] = START
            sub[sub == CROSS] = UP
            g[:, cols] = sub
        g = legalize(g)
    return collapse(g)


def otsl(grid: np.ndarray) -> str:
    """The grid as a string of OTSL tokens, one <nl> per row."""
    return "".join("".join(TOKENS[int(v)] for v in rw) + "<nl>" for rw in grid)
