//! Translate browser model outputs into the next bounded batch.
use crate::export::{invalid, Export};
use crate::legacy_page::assets::{Asset, Pixels};
use crate::processing::{self, formula_crops};
use crate::region_flow::{self, TableAction};
use crate::table_fallback;
use rapiddoc_core::Error;
use serde_json::{json, Value};

fn tokens(lines: &Value, bounds: Option<[i64; 4]>) -> Value {
    let mut out = Vec::new();
    for line in lines.as_array().into_iter().flatten() {
        let mut b = [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        for p in line["points"].as_array().into_iter().flatten() {
            let (Some(x), Some(y)) = (p[0].as_f64(), p[1].as_f64()) else {
                continue;
            };
            b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
        }
        if b[0] >= b[2] || b[1] >= b[3] {
            continue;
        }
        let text = line["text"].as_str().unwrap_or("").trim();
        let confidence = line["confidence"].as_f64().unwrap_or_default();
        if let Some(rect) = bounds {
            let [x, y, r, d] = rect.map(|n| n as f64);
            if !(x..=r).contains(&((b[0] + b[2]) / 2.)) || !(y..=d).contains(&((b[1] + b[3]) / 2.))
            {
                continue;
            }
            if confidence < 0.85 || text.is_empty() {
                return json!([]);
            }
            b = [b[0] - x, b[1] - y, b[2] - x, b[3] - y];
        }
        if confidence >= 0.5 && !text.is_empty() {
            out.push(json!({"bbox":b,"text":text}));
        }
    }
    Value::Array(out)
}

pub fn table_job(req: &Value, job: &mut Value, bbox: [i64; 4]) {
    let pdf = &req["table_tokens"][job["order"].to_string()];
    let projected = if pdf.as_array().is_some_and(|v| !v.is_empty()) {
        pdf.clone()
    } else {
        tokens(&req["lines"], Some(bbox))
    };
    if projected.as_array().is_some_and(|v| !v.is_empty()) {
        job["tokens"] = projected;
    } else {
        job["kind"] = json!("ocr");
    }
}

// Canvas width used by the shared LynxTSR grid module.
const SIDE: usize = 488;
#[allow(dead_code)]
#[path = "../../../../../rust/rapiddoc-inference/src/table/lynxtsr/columns.rs"]
mod columns;
#[allow(dead_code)]
#[path = "../../../../../rust/rapiddoc-inference/src/table/lynxtsr/grid.rs"]
mod grid;

// Changing OCR text does not change the splitter or head. Refill the existing
// cells, including merged spans, without another structure inference.
fn refill(job: &Value, local: &Value) -> Option<String> {
    use crate::table_transformer::{Cell, Token, cells_html};
    let tokens: Vec<Token> = serde_json::from_value(local.clone()).ok()?;
    let boxes = job["boxes"].as_array()?;
    let logic = job["logic"].as_array()?;
    if boxes.len() != logic.len() || boxes.len().checked_mul(tokens.len())? > 2_000_000 {
        return None;
    }
    let mut cells = Vec::new();
    for (bbox, span) in boxes.iter().zip(logic) {
        let [r, s, c, d]: [usize; 4] = serde_json::from_value(span.clone()).ok()?;
        if r > s || c > d || s >= 1024 || d >= 1024 {
            return None;
        }
        let range = |a, b| if a == b { vec![a] } else { vec![a, b] };
        cells.push(Cell {
            bbox: serde_json::from_value(bbox.clone()).ok()?,
            row_nums: range(r, s),
            column_nums: range(c, d),
            column_header: false,
            text: String::new(),
            spans: Vec::new(),
        });
    }
    for (i, t) in tokens.iter().enumerate() {
        let [l, t, r, b] = t.bbox;
        let (x, y) = ((l + r) / 2., (t + b) / 2.);
        let cell = cells.iter_mut().find(|c| {
            let [l, t, r, b] = c.bbox;
            (l..r).contains(&x) && (t..b).contains(&y)
        })?;
        cell.spans.push(i);
    }
    for c in &mut cells {
        c.text = grid::order_text(&c.spans, &tokens)
    }
    Some(cells_html(&cells))
}

fn table(job: &mut Value, result: &Value) -> Option<Value> {
    if job["kind"] == "ocr" {
        let local = tokens(result, None);
        if local == job["tokens"] || local == json!([]) {
            return Some(job["fallback"].take());
        }
        let retry = job.get("fallback").is_some();
        let html = if retry { refill(job, &local) } else { None };
        job["tokens"] = local;
        job["kind"] = json!("table");
        job["local"] = json!(true);
        if retry {
            return table(job, &json!({"html":html}));
        }
        return None;
    }
    let mut rows = json!([[], [], []]);
    for token in job["tokens"].as_array().into_iter().flatten() {
        let b = &token["bbox"];
        let text = token["text"]
            .as_str()
            .unwrap_or("")
            .replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;");
        rows[0]
            .as_array_mut()
            .unwrap()
            .push(json!([[b[0], b[1]], [b[2], b[3]]]));
        rows[1].as_array_mut().unwrap().push(json!(text));
        rows[2].as_array_mut().unwrap().push(json!(1));
    }
    let html = &result["html"];
    let q = table_fallback::quality(html, &rows, &[]);
    let loss = q.needs_fallback(0.2);
    let action = region_flow::table_action(
        !q.valid,
        loss,
        result["complete"] == false,
        job["local"] != true,
        true,
    );
    let candidate = if q.valid && !loss {
        html.clone()
    } else if job["fallback"]
        .as_str()
        .is_some_and(|s| s.starts_with("<table"))
    {
        job["fallback"].take()
    } else {
        json!(table_fallback::plain_html(&rows))
    };
    if action == TableAction::Backup {
        job["kind"] = json!("ocr");
        job["boxes"] = result["cell_bboxes"].clone();
        job["logic"] = result["logic_points"].clone();
        job["fallback"] = candidate;
        None
    } else {
        Some(candidate)
    }
}

fn formula(
    req: &Value,
    job: &mut Value,
    result: &Value,
    png: &[u8],
    assets: &mut Vec<Asset>,
) -> Result<Option<Value>, Error> {
    let latex = result
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect::<String>();
    if job["previous"].is_string() && !region_flow::usable_retry(&latex) {
        return Ok(Some(job["previous"].take()));
    }
    if job["inline"] == true && job["previous"].is_null() && region_flow::retry_inline(&latex) {
        let model = processing::convert(
            &json!({"regions":req["regions"],"layout_shape_mode":"rect","formula_enabled":true,"preserve_v4_regions":true,"geos_library":req["geos"]}),
        )?;
        let dets = model["layout_dets"].as_array().ok_or_else(invalid)?;
        let id = job["id"].as_str().ok_or_else(invalid)?;
        let i = id.parse::<usize>().map_err(|_| invalid())?;
        if dets.get(i).is_none_or(|d| d["category_id"] != 13) {
            return Err(invalid());
        }
        if png.get(25) != Some(&2) {
            return Ok(Some(json!(latex)));
        }
        let (w, h) =
            image::ImageReader::with_format(std::io::Cursor::new(png), image::ImageFormat::Png)
                .into_dimensions()
                .map_err(|_| invalid())?;
        let (w, h) = (i64::from(w), i64::from(h));
        let bounds = formula_crops::expand(i, dets, w, h, 2)?;
        if bounds[0] < 0 || bounds[1] < 0 || bounds[2] > w || bounds[3] > h {
            return Err(invalid());
        }
        if let Some((bbox, rgb)) =
            formula_crops::clipped_inline_formula_retry(dets, i, bounds, png)?
        {
            assets.push(Asset {
                name: id.into(),
                png: Pixels::rendered_rgb(rgb.w as u32, rgb.h as u32, rgb.data)?.png()?,
            });
            job["previous"] = json!(latex);
            job["bbox"] = json!(bbox);
            return Ok(None);
        }
    }
    Ok(Some(if latex.trim().is_empty() {
        Value::Null
    } else {
        json!(latex)
    }))
}

pub fn feedback(req: &Value, results: &[Value], png: &[u8]) -> Result<Export, Error> {
    let mut assets = Vec::new();
    let mut jobs = Vec::new();
    let mut values = Vec::new();
    for entry in results {
        let mut job = entry["job"].clone();
        let result = &entry["result"];
        let value = match job["region"].as_str() {
            Some("table") => table(&mut job, result),
            Some("formula") => formula(req, &mut job, result, png, &mut assets)?,
            Some("seal") => {
                let lines = result.as_array().map(Vec::as_slice).unwrap_or_default();
                if job["kind"] == "seal"
                    && !lines.is_empty()
                    && lines.iter().all(|l| l["text"].is_null())
                {
                    job["kind"] = json!("ocr");
                    None
                } else {
                    let text = lines
                        .iter()
                        .filter(|l| region_flow::seal_line(l["confidence"].as_f64().unwrap_or(1.)))
                        .filter_map(|l| l["text"].as_str())
                        .collect::<Vec<_>>()
                        .join(" ");
                    Some(json!(text))
                }
            }
            _ => return Err(invalid()),
        };
        if let Some(value) = value {
            values.push(json!({"order":job["order"],"slot":job["slot"],"value":value}));
        } else {
            jobs.push(job)
        }
    }
    Ok(Export {
        document: json!({"jobs":jobs,"values":values}),
        assets,
    })
}
