use crate::table_transformer::{Cell, Token};

pub(super) struct Grid {
    labels: Vec<Vec<u8>>,
    rows: Vec<usize>,
    cols: Vec<usize>,
}

impl Grid {
    pub(super) fn empty(nr: usize, nc: usize) -> Self {
        Self {
            labels: vec![vec![0; nc]; nr],
            rows: (0..nr).collect(),
            cols: (0..nc).collect(),
        }
    }

    fn legalize(&mut self) {
        for r in 0..self.rows.len() {
            for c in 0..self.cols.len() {
                let mut v = self.labels[r][c];
                if r == 0 && matches!(v, 2 | 3) {
                    v = u8::from(v == 3 && c > 0);
                }
                if c == 0 && matches!(v, 1 | 3) {
                    v = if v == 3 && r > 0 { 2 } else { 0 };
                }
                let up = (r > 0).then(|| self.labels[r - 1][c]);
                let left = (c > 0).then(|| self.labels[r][c - 1]);
                self.labels[r][c] = match v {
                    3 => {
                        2 * u8::from(up.is_some_and(|x| x != 0))
                            + u8::from(left.is_some_and(|x| x != 0))
                    }
                    2 if up == Some(1) => 0,
                    1 if left == Some(2) => 0,
                    _ => v,
                };
            }
        }
    }

    fn collapse(&mut self) {
        while self.rows.len() > 1 && self.cols.len() > 1 {
            let keep: Vec<_> = self
                .labels
                .iter()
                .map(|r| r.iter().any(|x| matches!(x, 0 | 1)))
                .collect();
            let previous = (self.rows.len(), self.cols.len());
            if keep.iter().any(|x| *x) {
                retain(&mut self.rows, &keep);
                retain(&mut self.labels, &keep);
            }
            let keep: Vec<_> = (0..self.cols.len())
                .map(|c| self.labels.iter().any(|r| matches!(r[c], 0 | 2)))
                .collect();
            if keep.iter().any(|x| *x) {
                retain(&mut self.cols, &keep);
                for row in &mut self.labels {
                    retain(row, &keep);
                }
            }
            if previous == (self.rows.len(), self.cols.len()) {
                break;
            }
            self.legalize();
        }
    }

    pub(super) fn cells(&self, x: &[f64], y: &[f64], scale: f64, tokens: &[Token]) -> Vec<Cell> {
        let (nr, nc) = (self.rows.len(), self.cols.len());
        let mut x: Vec<_> = self
            .cols
            .iter()
            .map(|&i| x[i] / scale)
            .chain(x.last().map(|v| v / scale))
            .collect();
        let mut y: Vec<_> = self
            .rows
            .iter()
            .map(|&i| y[i] / scale)
            .chain(y.last().map(|v| v / scale))
            .collect();
        let mut owners = vec![usize::MAX; nr * nc];
        let mut cells = Vec::new();
        let mut add = |owners: &mut [usize], r, c, r1, c1| {
            for j in r..r1 {
                owners[j * nc + c..j * nc + c1].fill(cells.len());
            }
            cells.push(Cell {
                bbox: [x[c], y[r], x[c1], y[r1]],
                row_nums: (r..r1).collect(),
                column_nums: (c..c1).collect(),
                column_header: false,
                text: String::new(),
                spans: Vec::new(),
            });
        };
        for r in 0..nr {
            for c in 0..nc {
                if self.labels[r][c] != 0 || owners[r * nc + c] != usize::MAX {
                    continue;
                }
                let mut c1 = c + 1;
                while c1 < nc && self.labels[r][c1] == 1 && owners[r * nc + c1] == usize::MAX {
                    c1 += 1;
                }
                let mut r1 = r + 1;
                while r1 < nr
                    && self.labels[r1][c] == 2
                    && (c..c1).all(|k| self.labels[r1][k] != 0 && owners[r1 * nc + k] == usize::MAX)
                {
                    r1 += 1;
                }
                add(&mut owners, r, c, r1, c1);
            }
        }
        for r in 0..nr {
            for c in 0..nc {
                if owners[r * nc + c] == usize::MAX {
                    add(&mut owners, r, c, r + 1, c + 1);
                }
            }
        }
        x.truncate(nc);
        y.truncate(nr);
        for (i, token) in tokens.iter().enumerate() {
            let [x0, y0, x1, y1] = token.bbox;
            let c = x[1..].partition_point(|edge| *edge <= (x0 + x1) / 2.);
            let r = y[1..].partition_point(|edge| *edge <= (y0 + y1) / 2.);
            cells[owners[r * nc + c]].spans.push(i);
        }
        cells.sort_by_key(|c| (c.row_nums[0], c.column_nums[0]));
        if nr >= 2 && nc >= 2 && cells.len() == nr * nc && tokens.len() >= nc * 2 {
            cells = recover_rows(cells, nc, tokens);
        }
        for cell in &mut cells {
            cell.text = order_text(&cell.spans, tokens);
        }
        cells
    }
}

// A missing separator can put two aligned numeric records in one tall row.
// Only consider unmerged grids, with an adjacent row to establish the pitch.
fn recover_rows(cells: Vec<Cell>, cols: usize, tokens: &[Token]) -> Vec<Cell> {
    let center = |id: usize| {
        let b = tokens[id].bbox;
        (b[1] + b[3]) * 0.5
    };
    let numeric = |id: usize| crate::table_transformer::is_numeric(tokens[id].text.trim());
    let height = |cell: &Cell| cell.bbox[3] - cell.bbox[1];
    let mut splits = Vec::new();
    for (r, row) in cells.chunks_exact(cols).enumerate() {
        let h = height(&row[0]);
        if h <= 0.
            || ![r.checked_sub(1), Some(r + 1)]
                .into_iter()
                .flatten()
                .filter_map(|n| cells.get(n * cols))
                .any(|other| (2. * height(other) - h).abs() < h * 0.2)
        {
            continue;
        }
        let mut upper = (f64::INFINITY, f64::NEG_INFINITY);
        let mut lower = upper;
        let mut numbers = 0;
        for cell in row {
            let [a, b] = cell.spans.as_slice() else {
                numbers = 0;
                break;
            };
            let (a, b) = (*a, *b);
            numbers += usize::from(numeric(a) && numeric(b));
            let (y1, y2) = (center(a), center(b));
            let (u, l) = (y1.min(y2), y1.max(y2));
            upper = (upper.0.min(u), upper.1.max(u));
            lower = (lower.0.min(l), lower.1.max(l));
        }
        if numbers >= 2
            && upper.0 >= row[0].bbox[1]
            && lower.1 <= row[0].bbox[3]
            && lower.0 - upper.1 > h * 0.35
            && upper.1 - upper.0 < h * 0.12
            && lower.1 - lower.0 < h * 0.12
        {
            splits.push((r, (upper.1 + lower.0) * 0.5));
        }
    }
    if splits.is_empty() {
        return cells;
    }
    let mut out = Vec::with_capacity(cells.len() + cols * splits.len());
    let mut cuts = splits.into_iter().peekable();
    let mut bottom = Vec::with_capacity(cols);
    for mut cell in cells {
        let r = cell.row_nums[0];
        let new_row = out.len() / cols;
        cell.row_nums[0] = new_row;
        if let Some(&(_, cut)) = cuts.peek().filter(|(index, _)| *index == r) {
            let mut second = cell.clone();
            cell.bbox[3] = cut;
            second.bbox[1] = cut;
            second.row_nums[0] += 1;
            cell.spans.retain(|&id| center(id) < cut);
            second.spans.retain(|&id| center(id) >= cut);
            bottom.push(second);
        }
        out.push(cell);
        if bottom.len() == cols {
            out.append(&mut bottom);
            cuts.next();
        }
    }
    out
}

fn retain<T>(values: &mut Vec<T>, keep: &[bool]) {
    let mut iter = keep.iter();
    values.retain(|_| *iter.next().unwrap());
}

fn cjk(c: char) -> bool {
    matches!(c as u32, 0x3040..=0x30ff | 0x3400..=0x9fff | 0xac00..=0xd7a3 | 0x20000..=0x323af)
}

fn join_parts<'a>(parts: impl IntoIterator<Item = &'a str>, across_rows: bool) -> String {
    let mut out = String::new();
    let mut previous = "";
    let mut url_path = false;
    for part in parts {
        let Some(right) = part.chars().next() else {
            continue;
        };
        let starts_url =
            across_rows && (part.starts_with("https://") || part.starts_with("http://"));
        let extends_url = url_path && !starts_url && !right.is_whitespace();
        let mut tail = previous.chars().rev();
        if let Some(left) = tail.next() {
            let compact = left.is_whitespace()
                || right.is_whitespace()
                || (cjk(left) && cjk(right))
                || (right.is_ascii_digit()
                    && tail.next().is_some_and(|c| {
                        (left == '.' && c.is_ascii_digit())
                            || (left == '-' && c.is_ascii_alphanumeric())
                    }));
            if extends_url
                || (across_rows && rapiddoc_core::cell_boundary::continues(previous, part))
            {
                if left == '\u{ad}' {
                    out.pop();
                }
            } else if !compact {
                out.push(' ');
            }
        }
        out.push_str(part);
        url_path = (starts_url || extends_url)
            && part.ends_with('/')
            && !part.contains(char::is_whitespace);
        previous = part;
    }
    out
}

#[test]
fn cell_boundaries() {
    for (parts, expected) in [
        (["https://ex.am/", "one/", "two"], "https://ex.am/one/two"),
        (
            ["https://ex.am/", "one/", "https://other/"],
            "https://ex.am/one/ https://other/",
        ),
        (["folder/", "one/", "two"], "folder/ one/ two"),
        (["12.", "34", "56"], "12.34 56"),
        (["https://ex.am/", "one/", " two"], "https://ex.am/one/ two"),
    ] {
        assert_eq!(join_parts(parts, true), expected);
    }
    for (left, right, expected) in [
        ("金额12.5", "00", "金额12.500"),
        ("设备000", "4", "设备0004"),
        ("17", "32", "17 32"),
        ("inter-", "national", "inter-national"),
        ("inter\u{ad}", "national", "international"),
    ] {
        assert_eq!(join_parts([left, right], true), expected);
    }
    assert_eq!(join_parts(["金额12.5", "00"], false), "金额12.5 00");
    assert_eq!(
        join_parts(
            ["中华", "人民", "12.", "35", "AB-", "123", "New", "York", "1", "2"],
            true
        ),
        "中华人民 12.35 AB-123 New York 1 2"
    );
}

pub(super) fn order_text(indices: &[usize], tokens: &[Token]) -> String {
    let mut words: Vec<_> = indices
        .iter()
        .map(|&i| {
            let t = &tokens[i];
            (
                (t.bbox[1] + t.bbox[3]) / 2.,
                t.bbox[0],
                (t.bbox[3] - t.bbox[1]).abs(),
                t.text.as_str(),
            )
        })
        .collect();
    words.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then(a.1.total_cmp(&b.1))
            .then(a.2.total_cmp(&b.2))
            .then(a.3.cmp(b.3))
    });
    let mut lines = Vec::new();
    let mut current: Vec<(f64, &str)> = Vec::new();
    let (mut top, mut height) = (0.0, 0.0_f64);
    fn flush<'a>(line: &mut Vec<(f64, &'a str)>) -> Vec<(f64, &'a str)> {
        line.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(b.1)));
        std::mem::take(line)
    }
    for (cy, x, h, text) in words {
        if !current.is_empty() && cy - top > 0.5 * height.max(h).max(1e-6) {
            lines.push(flush(&mut current));
        }
        if current.is_empty() {
            top = cy;
            height = h;
        }
        current.push((x, text));
    }
    if !current.is_empty() {
        lines.push(flush(&mut current));
    }
    let ordered: Vec<_> = lines
        .into_iter()
        .map(|line| join_parts(line.into_iter().map(|(_, text)| text), false))
        .collect();
    join_parts(ordered.iter().map(String::as_str), true)
}

pub(super) fn classify(nr: usize, nc: usize, scores: &[f32], row_scores: &[f32]) -> Grid {
    let mut grid = Grid::empty(nr, nc);
    let mut minimum = vec![1f32; nc];
    for (r, row) in grid.labels.iter_mut().enumerate() {
        for (c, label) in row.iter_mut().enumerate() {
            let values = &scores[(r * nc + c) * 4..][..4];
            let max = values[super::columns::argmax(values)];
            let weights: Vec<_> = values.iter().map(|v| (v - max).exp()).collect();
            let total = weights.iter().sum::<f32>();
            let join = weights[1] / total + weights[3] / total;
            minimum[c] = minimum[c].min(join);
            let mut label_scores = [values[0], values[1], values[2], values[3]];
            if join < 0.6 {
                label_scores[1] = -1e9;
                label_scores[3] = -1e9;
            }
            *label = super::columns::argmax(&label_scores) as u8;
            if r > 0 && row_scores[r] >= 0. {
                *label = if matches!(*label, 1 | 3) { 3 } else { 2 };
            }
        }
    }
    grid.legalize();
    let mut changed = false;
    for (c, score) in minimum.into_iter().enumerate().skip(1) {
        if f64::from(score) < 0.9 && grid.labels.iter().all(|r| matches!(r[c], 1 | 3)) {
            for row in &mut grid.labels {
                row[c] -= 1;
            }
            changed = true;
        }
    }
    if changed {
        grid.legalize();
    }
    grid.collapse();
    grid
}

#[test]
fn recover_aligned_records_only() {
    let mut tokens = Vec::new();
    for (y, words) in [(15., ["A&B", "10", "200"]), (25., ["B", "233", "40"])] {
        for (i, text) in words.into_iter().enumerate() {
            let x = i as f64 * 10. + 5.;
            tokens.push(Token {
                bbox: [x - 1., y - 1., x + 1., y + 1.],
                text: text.into(),
                block_num: 0,
                line_num: tokens.len(),
                span_num: 0,
                confidence: 1.,
            });
        }
    }
    let read = |grid: &Grid, words: &[Token]| {
        grid.cells(&[0., 10., 20., 30.], &[0., 10., 30.], 1., words)
    };
    let mut grid = Grid::empty(2, 3);
    let cells = read(&grid, &tokens);
    assert_eq!(cells.len(), 9);
    assert_eq!(cells[7].text, "233");
    assert_eq!(cells[7].row_nums, [2]);
    assert_eq!(cells[7].spans, [4]);
    assert!(crate::table_transformer::cells_html(&cells).contains("<td>A&amp;B</td>"));
    assert_eq!(read(&grid, &tokens[..5]).len(), 6);
    grid.labels[0][1] = 1;
    assert_eq!(read(&grid, &tokens).len(), 5);
}
