const SIDE: usize = 488;
const POS: usize = SIDE / 2;
fn color_canvas(bgr: &[u8], w: usize, h: usize, cw: usize, ch: usize) -> Vec<u8> {
    let resized = preprocess::resize_linear(bgr, w, h, cw, ch);
    let mut canvas = vec![0; SIDE * SIDE * 3];
    for (src, dst) in resized
        .chunks_exact(cw * 3)
        .zip(canvas.chunks_exact_mut(SIDE * 3))
    {
        dst[..src.len()].copy_from_slice(src);
    }
    canvas
}

const MAX_HEAD_CELLS: usize = 64 * 40;

fn canvas_size(w: usize, h: usize) -> (f64, usize, usize) {
    let scale = SIDE as f64 / w.max(h) as f64;
    let cw = ((w as f64 * scale) as usize).clamp(1, SIDE);
    let ch = ((h as f64 * scale) as usize).clamp(1, SIDE);
    (scale, cw, ch)
}

fn grid_boxes(xe: &[f64], ye: &[f64]) -> Vec<f32> {
    let (nr, nc) = (ye.len() - 1, xe.len() - 1);
    let mut boxes = Vec::with_capacity(nr * nc * 4);
    for y in ye.windows(2) {
        for x in xe.windows(2) {
            boxes.extend([x[0] as f32, y[0] as f32, x[1] as f32, y[1] as f32]);
        }
    }
    boxes
}

fn grid_edges(
    text: &columns::Text<'_>,
    w: usize,
    h: usize,
    rows: &[f32],
    cols: &[f32],
    counts: &[f32],
) -> (Vec<f64>, Vec<f64>) {
    let (scale, cw, ch) = canvas_size(w, h);
    let nr = (ch / 2 + 1).min(POS);
    let nc = (cw / 2 + 1).min(POS);
    let mut ye = vec![0.];
    ye.extend(
        columns::runs(&rows[..nr], 0, nr)
            .into_iter()
            .map(|(_, _, q)| (2 * q + 1) as f64),
    );
    ye.push(h as f64 * scale);
    let mut xe = vec![0.];
    xe.extend(
        text.cuts(&cols[..nc], columns::argmax(counts))
            .into_iter()
            .map(|q| (2 * q + 1) as f64),
    );
    xe.push(w as f64 * scale);
    (xe, ye)
}

// Structure-only output. OCR is attached by the caller after grid recovery.
fn structure(cells: &[crate::table_transformer::Cell]) -> serde_json::Value {
    let mut tokens = vec![String::from("<table>")];
    let mut boxes = Vec::new();
    let mut logic = Vec::new();
    let mut next_row = 0;
    for cell in cells {
        let r = cell.row_nums[0];
        let c = cell.column_nums[0];
        while next_row <= r {
            if next_row > 0 {
                tokens.push("</tr>".into());
            }
            tokens.push("<tr>".into());
            next_row += 1;
        }
        let mut tag = String::from("<td");
        for (attr, span) in [
            ("rowspan", cell.row_nums.len()),
            ("colspan", cell.column_nums.len()),
        ] {
            if span > 1 {
                tag.push_str(&format!(r#" {attr}="{span}""#));
            }
        }
        tag.push_str("></td>");
        tokens.push(tag);
        boxes.push(cell.bbox);
        logic.push([
            r,
            *cell.row_nums.last().unwrap(),
            c,
            *cell.column_nums.last().unwrap(),
        ]);
    }
    if next_row > 0 {
        tokens.push("</tr>".into());
    }
    tokens.push("</table>".into());
    serde_json::json!({"tokens": tokens, "cell_bboxes": boxes, "logic_points": logic})
}
