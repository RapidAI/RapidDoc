use crate::{error, preprocess};
use rapiddoc_core::{Error, ErrorCode};
use serde_json::{json, Value};

#[path = "../../../../../rust/rapiddoc-inference/src/table/lynxtsr/columns.rs"]
mod columns;
#[path = "../../../../../rust/rapiddoc-inference/src/table/lynxtsr/grid.rs"]
mod grid;
include!("../../../../../rust/rapiddoc-inference/src/table/lynxtsr/geometry.rs");

#[derive(Default)]
pub(super) struct Table {
    canvas: Vec<u8>,
    width: usize,
    height: usize,
    x: Vec<f64>,
    y: Vec<f64>,
}

impl Table {
    pub fn prepare(&mut self, bgr: &[u8], w: usize, h: usize) -> Value {
        let (_, cw, ch) = canvas_size(w, h);
        self.canvas = color_canvas(bgr, w, h, cw, ch);
        self.width = w;
        self.height = h;
        json!({"shape":[1,SIDE,SIDE,3], "address":self.canvas.as_ptr() as usize, "size":self.canvas.len()})
    }

    pub fn split(&mut self, data: &[f32], boxes: &mut Vec<f32>) -> Result<Value, Error> {
        if self.canvas.is_empty()
            || data.len() != POS * 2 + 64
            || !data.iter().all(|v| v.is_finite())
        {
            return Err(error(
                ErrorCode::InvalidInput,
                "Invalid LynxTSR splitter output",
            ));
        }
        let (_, cw, ch) = canvas_size(self.width, self.height);
        let text = columns::Text::new(&self.canvas, cw, ch);
        let (rows, rest) = data.split_at(POS);
        let (cols, counts) = rest.split_at(POS);
        (self.x, self.y) = grid_edges(&text, self.width, self.height, rows, cols, counts);
        let (nr, nc) = (self.y.len() - 1, self.x.len() - 1);
        if nr * nc > MAX_HEAD_CELLS {
            return Ok(json!({"skip":true}));
        }
        *boxes = grid_boxes(&self.x, &self.y);
        Ok(json!({"shape":[nr,nc,4],"address":boxes.as_ptr() as usize,"size":boxes.len()}))
    }

    pub fn decode(&self, cell: &[f32], row: &[f32], text: &str) -> Result<Value, Error> {
        if self.x.len() < 2 || self.y.len() < 2 {
            return Err(error(ErrorCode::InvalidInput, "Missing LynxTSR grid"));
        }
        let (nr, nc) = (self.y.len() - 1, self.x.len() - 1);
        let grid = if nr * nc > MAX_HEAD_CELLS {
            grid::Grid::empty(nr, nc)
        } else {
            if cell.len() != nr * nc * 4
                || row.len() != nr
                || !cell.iter().chain(row).all(|v| v.is_finite())
            {
                return Err(error(
                    ErrorCode::InvalidInput,
                    "Invalid LynxTSR head output",
                ));
            }
            grid::classify(nr, nc, cell, row)
        };
        let (scale, _, _) = canvas_size(self.width, self.height);
        let tokens: Vec<crate::table_transformer::Token> = if text.is_empty() {
            Vec::new()
        } else {
            serde_json::from_str(text).map_err(|e| error(ErrorCode::InvalidInput, e))?
        };
        let cells = grid.cells(&self.x, &self.y, scale, &tokens);
        let mut output = structure(&cells);
        if !text.is_empty() {
            output["html"] = json!(crate::table_transformer::cells_html(&cells));
            output["values"] = json!(cells.iter().map(|cell| &cell.text).collect::<Vec<_>>());
            let filled = cells.iter().filter(|cell| !cell.text.is_empty()).count();
            let expected =
                cells.len() - usize::from(cells.first().is_some_and(|c| c.text.is_empty()));
            output["complete"] = json!(
                cells.len() >= 4
                    && filled * 100 >= expected * 92
                    && tokens.len() <= cells.len() * 5
            );
        }
        Ok(output)
    }
}
