#![allow(dead_code)]
#[path = "../../../../../rust/rapiddoc-inference/src/ocr/preprocess.rs"]
mod preprocess;
#[path = "../../../../../rust/rapiddoc-inference/src/ocr/detection_preprocess.rs"]
mod detection_preprocess;
#[path = "../../../../../rust/rapiddoc-inference/src/ocr/detection.rs"]
mod detection;
#[path = "../../../../../rust/rapiddoc-inference/src/ocr/detection_geometry.rs"]
mod detection_geometry;
#[path = "../../../../../rust/rapiddoc-inference/src/ocr/detection_offset.rs"]
mod detection_offset;
#[path = "../../../../../rust/rapiddoc-inference/src/ocr/detection_mask.rs"]
mod detection_mask;
#[path = "../../../../../rust/rapiddoc-inference/src/ocr/ctc.rs"]
mod ctc;
#[path = "../../../../../rust/rapiddoc-inference/src/ocr/recognition_batch.rs"]
mod recognition_batch;
#[path = "../../../../../rust/rapiddoc-inference/src/ocr/numpy_argsort.rs"]
mod numpy_argsort;
#[path = "../../../../../rust/rapiddoc-inference/src/image/crop.rs"]
mod crop;
#[path = "../../../../../rust/rapiddoc-inference/src/layout/contour.rs"]
mod layout_contour;
#[path = "../../../../../rust/rapiddoc-inference/src/image/orientation.rs"]
mod orientation;
#[path = "../../../../../rust/rapiddoc-inference/src/table/transformer/structure.rs"]
mod table_transformer;
mod lynxtsr;
#[path = "../../../../../rust/rapiddoc-inference/src/formula/preprocess.rs"]
mod formula_preprocess;
#[path = "../../../../../rust/rapiddoc-inference/src/ocr/unicode_fix.rs"]
mod unicode_fix;
#[path = "../../../../../rust/rapiddoc-inference/src/image/pillow_resize.rs"]
mod pillow_resize;
use rapiddoc_core::{Error, ErrorCode};
use serde_json::{json, Value};
use std::cell::RefCell;
include!(concat!(env!("OUT_DIR"), "/adapted.rs"));
fn error(code: ErrorCode, v: impl std::fmt::Display) -> Error {
    Error {
        code,
        message: v.to_string(),
    }
}
#[derive(serde::Serialize)]
struct Orientation {
    rotation_degrees: u16,
    score: f32,
    margin: f32,
}
#[derive(Default)]
struct TensorOutput {
    shape: Vec<i64>,
    values: Vec<f32>,
}
fn main() {
    std::env::set_var("TOKENIZERS_PARALLELISM", "false")
}
#[derive(Default)]
struct Page {
    png: Vec<u8>,
    keys: Vec<u8>,
    width: usize,
    height: usize,
    input: Vec<f32>,
    table: lynxtsr::Table,
    first: Vec<f32>,
    second: Vec<f32>,
    ids: Vec<i64>,
    pdf_nodes: Vec<pdf_formula::PdfFormulaNode>,
    pdf_n_slots: usize,
    pdf_seq_len: usize,
    json: Vec<u8>,
}
thread_local! {static PAGE:RefCell<Page>=RefCell::default();}
fn buffer<T: Default + Clone>(v: &mut Vec<T>, n: usize) -> usize {
    v.resize(n, T::default());
    v.as_mut_ptr() as usize
}
#[no_mangle]
pub extern "C" fn reserve(kind: u32, n: usize) -> usize {
    if n > 32_000_000 {
        return 0;
    }
    PAGE.with_borrow_mut(|p| match kind {
        0 => buffer(&mut p.png, n),
        1 => buffer(&mut p.keys, n),
        2 => buffer(&mut p.first, n),
        3 => buffer(&mut p.second, n),
        4 => buffer(&mut p.ids, n),
        _ => 0,
    })
}
fn reply(f: impl FnOnce(&mut Page) -> Result<Value, Error>) -> usize {
    PAGE.with_borrow_mut(|p| {
        let value = f(p).unwrap_or_else(|e| json!({"error":e.message}));
        p.json = serde_json::to_vec(&value).unwrap();
        p.json.as_ptr() as usize
    })
}
#[no_mangle]
pub extern "C" fn prepare(kind: u32) -> usize {
    reply(|p| {
        if kind == 4 {
            let meta_str =
                std::str::from_utf8(&p.keys).map_err(|e| error(ErrorCode::InvalidInput, e))?;
            let req: Value =
                serde_json::from_str(meta_str).map_err(|e| error(ErrorCode::InvalidInput, e))?;
            let nodes: Vec<pdf_formula::PdfFormulaNode> =
                serde_json::from_value(req["nodes"].clone())
                    .map_err(|e| error(ErrorCode::InvalidInput, e))?;
            if nodes.is_empty()
                || !nodes.iter().any(|nd| !nd.is_rule)
                || nodes.len() > pdf_formula::DEFAULT_MAX_NODES
            {
                let reason = if nodes.is_empty() {
                    "no_glyphs"
                } else if !nodes.iter().any(|nd| !nd.is_rule) {
                    "rules_only"
                } else {
                    "too_long"
                };
                return Ok(json!({"skip": true, "reason": reason}));
            }
            let config_str = req["config_json"]
                .as_str()
                .ok_or_else(|| error(ErrorCode::InvalidInput, "Missing config_json"))?;
            let vocab_str = req["vocab_json"]
                .as_str()
                .ok_or_else(|| error(ErrorCode::InvalidInput, "Missing vocab_json"))?;
            let meta = pdf_formula::PdfFormulaMeta::from_json_strings(config_str, vocab_str)?;
            let feats = pdf_formula::build_sequence_tensors(
                &nodes,
                &p.png,
                &meta.vocab,
                meta.n_slots,
                meta.n_char_vocab,
                meta.bmp_size,
            );
            p.pdf_nodes = nodes;
            p.pdf_n_slots = meta.n_slots;
            p.pdf_seq_len = feats.seq_len;
            p.ids = feats.char_ids;
            p.input = feats.node_feats;
            p.first = feats.glyph_bmps;
            p.second = feats.pair_feats;
            return Ok(json!({
                "skip": false,
                "seq_len": feats.seq_len,
                "n_slots": meta.n_slots,
                "bmp_size": feats.bmp_size,
                "char_ids": {"address": p.ids.as_ptr() as usize, "size": p.ids.len()},
                "node_feats": {"address": p.input.as_ptr() as usize, "size": p.input.len()},
                "glyph_bmps": {"address": p.first.as_ptr() as usize, "size": p.first.len()},
                "pair_feats": {"address": p.second.as_ptr() as usize, "size": p.second.len()},
            }));
        }
        let (shape, values) = if kind == 3 {
            let v = formula_preprocess::from_png(&p.png, 384, 384)?;
            (v.shape, v.values)
        } else {
            let (mut bgr, w, h) = if kind == 2 {
                preprocess::decode_pipeline_rgb(&p.png, 16_000_000)?
            } else {
                preprocess::decode_png(&p.png, 16_000_000)?
            };
            p.width = w;
            p.height = h;
            let t = match kind {
                0 => {
                    for px in bgr.chunks_exact_mut(3) {
                        px.swap(0, 2)
                    }
                    orientation::prepare_rgb(&bgr, w, h, 16_000_000, 32_000_000)?
                }
                1 => return Ok(p.table.prepare(&bgr, w, h)),
                _ => seal::prepare(&bgr, w, h)?,
            };
            (t.shape, t.values)
        };
        p.input = values;
        Ok(json!({"shape":shape,"address":p.input.as_ptr() as usize,"size":p.input.len()}))
    })
}
#[no_mangle]
pub extern "C" fn split() -> usize {
    reply(|p| p.table.split(&p.first, &mut p.input))
}
#[no_mangle]
pub extern "C" fn decode(kind: u32, a: usize, b: usize) -> usize {
    reply(|p| {
        let dict = std::str::from_utf8(&p.keys).map_err(|e| error(ErrorCode::InvalidInput, e))?;
        let tensor = |shape, values| TensorOutput { shape, values };
        let first = std::mem::take(&mut p.first);
        let (w, h) = (p.width, p.height);
        Ok(match kind {
            0 => json!(orientation_output(dict, tensor(vec![1, 4], first))?),
            1 => return p.table.decode(&first, &p.second, dict),
            2 => json!(seal::polygons(&first, a, b, w, h)?),
            4 => {
                let info: Value =
                    serde_json::from_str(dict).map_err(|e| error(ErrorCode::InvalidInput, e))?;
                let slice = |name: &str| -> Result<(&[f32], usize), Error> {
                    let entry = &info[name];
                    let off = entry["offset"].as_u64().ok_or_else(|| {
                        error(ErrorCode::InvalidInput, format!("Missing offset for {name}"))
                    })? as usize;
                    let len = entry["len"].as_u64().ok_or_else(|| {
                        error(ErrorCode::InvalidInput, format!("Missing len for {name}"))
                    })? as usize;
                    let last = entry["last"].as_u64().ok_or_else(|| {
                        error(ErrorCode::InvalidInput, format!("Missing last for {name}"))
                    })? as usize;
                    let end = off.checked_add(len).ok_or_else(|| {
                        error(ErrorCode::InvalidInput, "Logit offset overflow")
                    })?;
                    if end > first.len() {
                        return Err(error(ErrorCode::InvalidInput, "Logit slice out of bounds"));
                    }
                    Ok((&first[off..end], last))
                };
                let (arc_l, _) = slice("arc_logits")?;
                let (rel_l, n_rels) = slice("rel_logits")?;
                let (kind_l, n_kinds) = slice("kind_logits")?;
                let (fcmd_l, n_fcmds) = slice("font_cmd_logits")?;
                let (env_l, n_envs) = slice("env_logits")?;
                let (sym_l, n_syms) = slice("sym_logits")?;
                let (slot_l, n_slot_cls) = slice("slot_use_logits")?;
                let min_conf = info["min_conf"]
                    .as_f64()
                    .unwrap_or(pdf_formula::DEFAULT_MIN_CONF);
                let pred = pdf_formula::decode_pdf_formula_with_policy(
                    &p.pdf_nodes,
                    p.pdf_n_slots,
                    p.pdf_seq_len,
                    arc_l,
                    rel_l,
                    n_rels,
                    kind_l,
                    n_kinds,
                    fcmd_l,
                    n_fcmds,
                    env_l,
                    n_envs,
                    sym_l,
                    n_syms,
                    slot_l,
                    n_slot_cls,
                    min_conf,
                    !info["pdf_only"].as_bool().unwrap_or(false),
                );
                json!(pred)
            }
            _ => {
                let ids = p
                    .ids
                    .iter()
                    .map(|&id| u32::try_from(id).map_err(|e| error(ErrorCode::InvalidInput, e)))
                    .collect::<Result<Vec<_>, _>>()?;
                json!(formula::Decoder::new(dict)?.decode(&[ids])?)
            }
        })
    })
}
#[no_mangle]
pub extern "C" fn length() -> usize {
    PAGE.with_borrow(|p| p.json.len())
}
#[no_mangle]
pub extern "C" fn release() {
    PAGE.with_borrow_mut(|p| *p = Page::default())
}
