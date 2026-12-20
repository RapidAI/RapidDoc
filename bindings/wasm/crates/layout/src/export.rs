// Adapt OCR polygons and native PDF text lines to the existing legacy page API.
use crate::{legacy_page, legacy_paragraphs, processing};
use rapiddoc_core::{Error, ErrorCode};
use serde_json::{json, Value};
fn invalid() -> Error {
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
        || legacy_page::with_host_page_budget(|| assemble(req, png)),
    )
}
fn assemble(req: &Value, png: &[u8]) -> Result<Export, Error> {
    let enabled = req["formula_results"].is_array() || req["prepare_regions"]["formula"] == true;
    let mut model = processing::convert(
        &json!({"regions":req["regions"],"layout_shape_mode":"rect","formula_enabled":enabled,"preserve_v4_regions":true,"geos_library":req["geos"]}),
    )?;
    if req["prepare_regions"].is_object() {
        let settings = &req["prepare_regions"];
        let (mut rgb, w, h) = crate::preprocess::decode_png(png, 16_000_000)?;
        for pixel in rgb.chunks_exact_mut(3) {
            pixel.swap(0, 2);
        }
        let pixels = legacy_page::assets::Pixels::rendered_rgb(w as u32, h as u32, rgb)?;
        let mut assets = Vec::new();
        let mut jobs = Vec::new();
        let mut remaining = 16_000_000usize;
        for (i, det) in model["layout_dets"]
            .as_array()
            .ok_or_else(invalid)?
            .iter()
            .enumerate()
        {
            let kind = match det["original_label"].as_str() {
                Some("display_formula" | "inline_formula") => "formula",
                Some("table") => "table",
                Some("seal") => "seal",
                _ => continue,
            };
            if settings[kind] != true {
                continue;
            }
            let bbox = processing::rect(det)?.map(|v| v.round() as i64);
            let crop = pixels.crop(bbox)?;
            remaining = remaining
                .checked_sub(crop.width * crop.height)
                .ok_or_else(invalid)?;
            jobs.push(
                json!({"id":i.to_string(),"order":det["original_order"],"kind":kind,"bbox":bbox}),
            );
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
            .filter(|(_, d)| matches!(d["category_id"].as_u64(), Some(8 | 13 | 14)))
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
    if let Some(lines) = req["lines"].as_array() {
        for l in lines {
            let poly = l["points"]
                .as_array()
                .ok_or_else(invalid)?
                .iter()
                .flat_map(|p| [&p[0], &p[1]])
                .collect::<Vec<_>>();
            dets.push(
                json!({"category_id":15,"poly":poly,"score":l["confidence"],"text":l["text"]}),
            );
        }
    } else if enabled {
        let mut tasks = Vec::new();
        for (index, det) in dets.iter_mut().enumerate() {
            let rect = processing::rect(det)?;
            det["bbox"] = json!(rect);
            if matches!(det["category_id"].as_u64(), Some(0 | 1 | 2 | 9)) {
                tasks.push(json!({"layout_index": index, "useful_list":[0,0,0,0,req["width"],req["height"],req["width"],req["height"]]}));
            }
        }
        let mut native = req["native"].clone();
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
        let mut plan = processing::native_ocr::plan(&json!({
            "plan":{"model":model,"ocr":tasks}, "native_page":native,
            "scale":scale,"use_det_mode":"txt"
        }))?;
        model = plan["model"].take();
    } else {
        for b in req["native"]["blocks"].as_array().ok_or_else(invalid)? {
            for line in b["lines"].as_array().ok_or_else(invalid)? {
                let [x, y, r, t] =
                    [0, 1, 2, 3].map(|k| line["bbox"][k].as_f64().unwrap_or(f64::NAN) * scale);
                dets.push(json!({"category_id":15,"poly":[x,y,r,y,r,t,x,t],"score":1.0,"text":""}));
            }
        }
    }
    let mut q = json!({"model":model,"formula_enabled":enabled,"preserve_v4_regions":true,"page_width":w,"page_height":h,"page_index":idx,"scale":scale});
    if !req["native"].is_null() {
        q["native_page"] = req["native"].clone()
    }
    let out = legacy_page::assets::assemble(&q, png, &[], false, 0.8)?;
    if !out.ocr_images.is_empty() {
        return Err(Error {
            code: ErrorCode::Unsupported,
            message: "Native text requires additional OCR crops".into(),
        });
    }
    let page = if out.page.is_null() {
        json!({"preproc_blocks":[],"page_idx":idx,"page_size":[w as i64,h as i64],"discarded_blocks":[]})
    } else {
        out.page
    };
    let mut pages = json!([page]);
    if enabled {
        pages = legacy_page::optimize_formula_numbers(&pages)?;
        if req["lines"].is_array() {
            legacy_page::recover_ocr_formula_numbers(&mut pages[0])?;
        }
    }
    let pages = legacy_paragraphs::split(&pages)?;
    let render = |mode: &str| {
        legacy_page::render(&json!({"pages":pages,"image_path_prefix":"images/","make_mode":mode}))
    };
    Ok(Export {
        document: json!({"middle_json":pages,"markdown":render("mm_markdown")?,"content_list_json":render("content_list")?}),
        assets: out.assets,
    })
}
