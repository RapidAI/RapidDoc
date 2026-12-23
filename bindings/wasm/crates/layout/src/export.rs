// Adapt OCR polygons and native PDF text lines to the existing legacy page API.
use crate::{document_output, legacy_page, processing};
use rapiddoc_core::{Error, ErrorCode};
use serde_json::{json, Value};
pub(super) fn invalid() -> Error {
    Error {
        code: ErrorCode::InvalidInput,
        message: "Invalid page data".into(),
    }
}
#[allow(dead_code)]
#[path = "../../../../../rust/rapiddoc/src/processing/formula/formulas.rs"]
mod formulas;

pub struct Export {
    pub document: Value,
    pub assets: Vec<legacy_page::assets::Asset>,
}
pub fn page(req: &Value, png: &[u8]) -> Result<Export, Error> {
    legacy_page::with_host_resources(
        legacy_page::HostResources {
            max_work: Some(10_000_000),
            max_json_nodes: Some(1_000_000),
            max_json_bytes: Some(32_000_000),
            max_output_bytes: Some(8_000_000),
            max_candidate_members: Some(20_000),
        },
        || legacy_page::with_host_page_budget(|| assemble(req, png, true)),
    )
}
fn require_ocr() -> Export {
    Export {
        document: json!({"error":"Native text requires additional OCR crops","code":"native_ocr_required"}),
        assets: Vec::new(),
    }
}
fn assemble(req: &Value, png: &[u8], allow_native: bool) -> Result<Export, Error> {
    use crate::region_flow::Region;
    if let Some(results) = req["region_feedback"].as_array() {
        return crate::regions::feedback(req, results, png);
    }
    let enabled = req["formula_results"].is_array() || req["prepare_regions"]["formula"] == true;
    let mut model = processing::convert(
        &json!({"regions":req["regions"],"layout_shape_mode":"rect","formula_enabled":enabled,"preserve_v4_regions":true,"geos_library":req["geos"]}),
    )?;
    if req["prepare_regions"].is_object() {
        let settings = &req["prepare_regions"];
        let (rgb, w, h) = crate::page_rgb(png)?;
        let pixels = legacy_page::assets::Pixels::rendered_rgb(w as u32, h as u32, rgb)?;
        let mut assets = Vec::new();
        let mut jobs = Vec::new();
        let mut remaining = 16_000_000usize;
        let dets = model["layout_dets"].as_array().ok_or_else(invalid)?;
        let mut slot = 0;
        for (i, det) in dets.iter().enumerate() {
            let Some(region) = Region::detection(det) else {
                continue;
            };
            let kind = region.key();
            if settings[kind] != true
                || (region == Region::Table
                    && settings["skip"][det["original_order"].to_string()] == true)
            {
                continue;
            }
            let bbox = if region == Region::Formula {
                processing::formula_crops::expand(i, dets, w as i64, h as i64, 2)?
            } else {
                processing::rect(det)?.map(|v| v.round() as i64)
            };
            let crop = pixels.crop(bbox)?;
            remaining = remaining
                .checked_sub(crop.width * crop.height)
                .ok_or_else(invalid)?;
            let mut job =
                json!({"id":i.to_string(),"order":det["original_order"],"kind":kind,"bbox":bbox});
            job["region"] = json!(kind);
            match region {
                Region::Formula => {
                    job["slot"] = json!(slot);
                    job["inline"] = json!(det["category_id"] == 13);
                    slot += 1;
                }
                Region::Table => crate::regions::table_job(req, &mut job, bbox),
                Region::Seal => {}
            }
            jobs.push(job);
            assets.push(legacy_page::assets::Asset {
                name: i.to_string(),
                png: crop.png()?,
            });
        }
        return Ok(Export {
            document: json!({"jobs":jobs}),
            assets,
        });
    }
    if enabled {
        let tasks: Vec<_> = model["layout_dets"]
            .as_array()
            .ok_or_else(invalid)?
            .iter()
            .enumerate()
            .filter(|(_, d)| Region::detection(d) == Some(Region::Formula))
            .map(|(index, _)| json!({"source":index.to_string(),"layout_index":index}))
            .collect();
        let mut result = formulas::apply(
            &json!({"plans":[{"model":model,"formulas":tasks}],"results":req["formula_results"]}),
        )?;
        model = result[0]["model"].take();
    }
    let dets = model["layout_dets"].as_array_mut().ok_or_else(invalid)?;
    for det in dets.iter_mut() {
        if let Some(result) = req["region_results"].get(det["original_order"].to_string()) {
            if det["original_label"] == "table" && result.is_string() {
                det["html"] = result.clone();
                if result.as_str().is_some_and(|s| s.starts_with("<p>")) {
                    det["text_fallback"] = json!(true);
                }
            } else if det["original_label"] == "seal" && result.is_string() {
                det["text"] = result.clone();
            }
        }
    }
    let idx = req["index"].as_u64().ok_or_else(invalid)?;
    let scale = req["scale"]
        .as_f64()
        .filter(|s| *s > 0.)
        .ok_or_else(invalid)?;
    let w = req["width"].as_f64().ok_or_else(invalid)? / scale;
    let h = req["height"].as_f64().ok_or_else(invalid)? / scale;
    let mut spans = Vec::new();
    if let Some(lines) = req["lines"].as_array() {
        spans.reserve(lines.len());
        for l in lines {
            let poly = l["points"]
                .as_array()
                .ok_or_else(invalid)?
                .iter()
                .flat_map(|p| [&p[0], &p[1]])
                .collect::<Vec<_>>();
            spans.push(
                json!({"category_id":15,"poly":poly,"score":l["confidence"],"text":l["text"]}),
            );
        }
    }
    let facts = if req["native"].is_object() {
        &req["native"]
    } else {
        &req["supplement"]
    };
    let mut use_native = allow_native && facts.is_object();
    if use_native {
        let mut tasks = Vec::new();
        for (index, det) in dets.iter_mut().enumerate() {
            let rect = processing::rect(det)?;
            det["bbox"] = json!(rect);
            if matches!(det["category_id"].as_u64(), Some(0 | 1 | 2 | 9)) {
                let [l, t, r, b] = rect.map(|n| n.round() as i64);
                tasks.push(json!({"layout_index":index,"useful_list":[0,0,l,t,r,b,(r-l).max(1),(b-t).max(1)]}));
            }
        }
        let mut native = facts.clone();
        // PDFium may assign a synthetic space the entire gap before a number.
        // Use visible glyph bounds for grouping, retaining the original text for fill.
        for block in native["blocks"].as_array_mut().ok_or_else(invalid)? {
            for line in block["lines"].as_array_mut().ok_or_else(invalid)? {
                for span in line["spans"].as_array_mut().ok_or_else(invalid)? {
                    if !span["text"].as_str().is_some_and(|s| s.trim() != s) {
                        continue;
                    }
                    let mut left = f64::INFINITY;
                    let mut right = f64::NEG_INFINITY;
                    for glyph in span["chars"].as_array().ok_or_else(invalid)? {
                        if glyph["char"].as_str().is_some_and(|s| !s.trim().is_empty()) {
                            left = left.min(glyph["bbox"][0].as_f64().ok_or_else(invalid)?);
                            right = right.max(glyph["bbox"][2].as_f64().ok_or_else(invalid)?);
                        }
                    }
                    if left < right {
                        let bbox = span["bbox"]
                            .as_array_mut()
                            .filter(|v| v.len() == 4)
                            .ok_or_else(invalid)?;
                        bbox[0] = json!(left);
                        bbox[2] = json!(right);
                    }
                }
            }
        }
        let mut plan = processing::native_ocr::plan_page(
            model,
            &Value::Array(tasks),
            &native,
            scale,
            true,
            "auto",
        )?;
        let mut pending = Vec::new();
        let mut pixels = None;
        for task in plan["detect"].as_array().ok_or_else(invalid)? {
            let u = &task["useful_list"];
            let n = |i: usize| u[i].as_f64().ok_or_else(invalid);
            let bounds = [n(2)?, n(3)?, n(4)?, n(5)?];
            let mut bands = Vec::new();
            if let Some(rows) = task.get("native_row_bands") {
                bands = processing::native_ocr::row_bands(rows)?;
                for [start, end] in &mut bands {
                    *start += bounds[1];
                    *end += bounds[1];
                }
                if pixels.is_none() {
                    // Foreground detection uses the channel mean, independent of RGB order.
                    pixels = Some(crate::page_rgb(png)?);
                }
                let (rgb, width, height) = pixels.as_ref().unwrap();
                if !processing::native_ocr::has_uncovered_row_ink(
                    rgb, *width, *height, bounds, &bands,
                ) {
                    continue;
                }
            }
            if !req["lines"].is_array() {
                return Ok(require_ocr());
            }
            pending.push((bounds, bands));
        }
        // A retry with no missing rows came from a failed native fill.
        // In that case the full OCR result replaces the unusable text layer.
        use_native = !req["lines"].is_array() || !pending.is_empty();
        model = plan["model"].take();
        if use_native {
            spans.retain_mut(|span| {
                let Some(([x0, y0, x1, y1], ..)) = crate::recovery::region(span) else {
                    return false;
                };
                // The fill pass must leave already recognized spans intact.
                span["docvortex_native_text"] = Value::Bool(true);
                let (x, y) = ((x0 + x1) * 0.5, (y0 + y1) * 0.5);
                pending.iter().any(|([l, t, r, b], bands)| {
                    *l <= x
                        && x <= *r
                        && *t <= y
                        && y <= *b
                        && processing::native_ocr::missing_row([y0, y1], bands)
                })
            });
        } else {
            model["layout_dets"]
                .as_array_mut()
                .ok_or_else(invalid)?
                .retain(|d| d["category_id"] != 15);
        }
    } else if !req["lines"].is_array() {
        return Err(invalid());
    }
    let recovery = crate::recovery::TextRecovery::new(use_native, false, false);
    let dets = model["layout_dets"].as_array_mut().ok_or_else(invalid)?;
    if recovery.body {
        crate::recovery::recover_full_page(
            req["scanned"] == true,
            dets,
            &mut spans,
            w * scale,
            h * scale,
        );
    }
    dets.extend(spans);
    recovery.finish(&mut model, facts, scale, w * scale, h * scale);
    // A fully recovered page has no layout anchors for the block sorter.
    // Recovery already emits groups in reading order.
    for (index, det) in model["layout_dets"]
        .as_array_mut()
        .ok_or_else(invalid)?
        .iter_mut()
        .enumerate()
    {
        if det["category_id"] == 1 && det["original_order"].is_null() {
            det["original_order"] = index.into();
        }
    }
    let mut q = json!({"formula_enabled":enabled,"preserve_v4_regions":true,"page_width":w,"page_height":h,"page_index":idx,"scale":scale});
    q["model"] = model;
    if use_native {
        q["native_page"] = facts.clone()
    }
    let out = legacy_page::assets::assemble(&q, png, &[], false, 0.8)?;
    if !out.ocr_images.is_empty() {
        if use_native && req["lines"].is_array() {
            // Native fill also needs a repair. Reuse OCR already in hand once.
            return assemble(req, png, false);
        }
        return Ok(require_ocr());
    }
    let page = legacy_page::page_or_empty(out.page, &q);
    let pages = legacy_page::finish_batch(Value::Array(vec![page]), &[!use_native])?;
    Ok(Export {
        document: document_output::render_pdf(pages)?,
        assets: out.assets,
    })
}
