//! LynxTSR FP32, adapted from torvexlabs/lynxtsr glue.py, reader.py and table.py.
//! Upstream revision 6f18fee3ba4dd3384eae5caeb0c31f8df8bd1c18. See LICENSE and NOTICE.
mod columns;
mod grid;
mod reread;

pub use reread::refine_cell_text;

use crate::{
    Device, Model, error, preprocess,
    table_transformer::{Cell, Token},
};
use ort::{
    memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType},
    session::SessionOutputs,
    value::{DynValue, Tensor},
};
use rapiddoc_core::{Error, ErrorCode};

const SIDE: usize = 488;
const POS: usize = SIDE / 2;
const SPLITTER_ELEMENTS: usize = POS * 2 + 64 + 96 * (122 * 122 + 61 * 61);
const SPLITTER_OUTPUTS: [&str; 5] = [
    "fetch_name_0",
    "fetch_name_1",
    "fetch_name_2",
    "fetch_name_3",
    "fetch_name_4",
];

fn invalid(message: impl std::fmt::Display) -> Error {
    error(ErrorCode::InvalidInput, message)
}

fn floats<'a>(value: &'a DynValue, expected: &[i64]) -> Result<&'a [f32], Error> {
    let (shape, data) = value.try_extract_tensor::<f32>().map_err(invalid)?;
    if &shape[..] != expected || data.iter().any(|v| !v.is_finite()) {
        return Err(invalid("Unexpected LynxTSR tensor shape or value"));
    }
    Ok(data)
}

fn select<'a>(outputs: &'a SessionOutputs<'_>, name: &str) -> Result<&'a DynValue, Error> {
    outputs
        .get(name)
        .ok_or_else(|| invalid(format!("Missing LynxTSR output: {name}")))
}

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

fn merge(
    head: &mut Model,
    f0: &DynValue,
    f1: &DynValue,
    xe: &[f64],
    ye: &[f64],
    cuda: bool,
) -> Result<grid::Grid, Error> {
    let (nr, nc) = (ye.len() - 1, xe.len() - 1);
    let mut boxes = Vec::with_capacity(nr * nc * 4);
    for y in ye.windows(2) {
        for x in xe.windows(2) {
            boxes.extend([x[0] as f32, y[0] as f32, x[1] as f32, y[1] as f32]);
        }
    }
    let boxes = Tensor::from_array(([nr, nc, 4], boxes)).map_err(invalid)?;
    let session = &mut head.session;
    head.calibration.choose(session, &mut head.device, |s| {
        s.run(ort::inputs!["f0" => f0, "f1" => f1, "boxes" => &boxes])
    })?;
    let mut binding;
    let out = if cuda {
        binding = session.create_binding().map_err(invalid)?;
        binding.bind_input("f0", f0).map_err(invalid)?;
        binding.bind_input("f1", f1).map_err(invalid)?;
        binding.bind_input("boxes", &boxes).map_err(invalid)?;
        let cpu = MemoryInfo::default();
        binding
            .bind_output_to_device("cell", &cpu)
            .map_err(invalid)?;
        binding
            .bind_output_to_device("row", &cpu)
            .map_err(invalid)?;
        session.run_binding(&binding).map_err(invalid)?
    } else {
        session
            .run(ort::inputs!["f0" => f0, "f1" => f1, "boxes" => boxes])
            .map_err(invalid)?
    };
    let cell = floats(select(&out, "cell")?, &[nr as i64, nc as i64, 4])?;
    let row = floats(select(&out, "row")?, &[nr as i64])?;
    Ok(grid::classify(nr, nc, cell, row))
}

pub(crate) fn recognize(
    splitter: &mut Model,
    head: &mut Model,
    png: &[u8],
    ocr: &[Token],
) -> Result<Vec<Cell>, Error> {
    if splitter.max_elements < SPLITTER_ELEMENTS {
        return Err(error(
            ErrorCode::ResourceLimit,
            "LynxTSR splitter exceeds the tensor budget",
        ));
    }
    let (bgr, w, h) = preprocess::decode_png(png, 16_000_000)?;
    let scale = SIDE as f64 / w.max(h) as f64;
    let cw = ((w as f64 * scale) as usize).clamp(1, SIDE);
    let ch = ((h as f64 * scale) as usize).clamp(1, SIDE);
    let input = Tensor::from_array(([1, SIDE, SIDE, 3], color_canvas(&bgr, w, h, cw, ch)))
        .map_err(invalid)?;
    let (_, canvas) = input.extract_tensor();
    let text = columns::Text::new(canvas, cw, ch);
    splitter.calibration.choose(&mut splitter.session, &mut splitter.device, |s| {
        s.run(ort::inputs!["canvas" => &input])
    })?;
    let cuda = splitter.device == Device::Cuda && head.device == Device::Cuda;
    let mut binding;
    let out = if cuda {
        binding = splitter.session.create_binding().map_err(invalid)?;
        binding.bind_input("canvas", &input).map_err(invalid)?;
        let cpu = MemoryInfo::default();
        let gpu = MemoryInfo::new(
            AllocationDevice::CUDA,
            0,
            AllocatorType::Device,
            MemoryType::Default,
        )
        .map_err(invalid)?;
        for (i, name) in SPLITTER_OUTPUTS.into_iter().enumerate() {
            binding
                .bind_output_to_device(name, if i < 3 { &cpu } else { &gpu })
                .map_err(invalid)?;
        }
        splitter.session.run_binding(&binding).map_err(invalid)?
    } else {
        splitter
            .session
            .run(ort::inputs!["canvas" => &input])
            .map_err(invalid)?
    };
    let rows = floats(select(&out, "fetch_name_0")?, &[1, POS as i64])?;
    let cols = floats(select(&out, "fetch_name_1")?, &[1, POS as i64])?;
    let counts = floats(select(&out, "fetch_name_2")?, &[1, 64])?;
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
    let (nr, nc) = (ye.len() - 1, xe.len() - 1);
    let grid = if nr * nc <= 64 * 40 {
        if head.max_elements < SPLITTER_ELEMENTS - POS * 2 - 64 + nr * nc * 4 {
            return Err(error(
                ErrorCode::ResourceLimit,
                "LynxTSR head exceeds the tensor budget",
            ));
        }
        merge(
            head,
            select(&out, "fetch_name_3")?,
            select(&out, "fetch_name_4")?,
            &xe,
            &ye,
            cuda,
        )?
    } else {
        grid::Grid::empty(nr, nc)
    };
    Ok(grid.cells(&xe, &ye, scale, ocr))
}
