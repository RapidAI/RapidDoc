//! 旧整表脚本样式渲染及 recover_table_result；阶段之间共享工作预算。
use super::{
    build_side_index, cell_side_map_by_glyphs, clusters, preparation, render_cell_parts_with_work,
    source_value, CellRender, SourceMap,
};
use crate::legacy_model::{
    table_native_candidate, table_native_engine, table_native_multiline::spatial,
};
use crate::legacy_page::{invalid, limit, validate_tree, Work};
use rapiddoc_core::Error;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};

fn original(result: &Value) -> Result<String, Error> {
    let html = result["html"].as_str().ok_or_else(invalid)?;
    if html.len() > rapiddoc_core::resources::limit(4_000_000) {
        return Err(limit());
    }
    Ok(html.to_owned())
}
pub fn render(v: &Value) -> Result<String, Error> {
    validate_tree(v)?;
    render_with_work(v, &mut Work(0))
}
pub(in crate::processing) fn render_with_work(v: &Value, work: &mut Work) -> Result<String, Error> {
    render_parts(
        &v["table_input"],
        &v["result"],
        &v["tight_bboxes"],
        &v["origins"],
        v.get("preserve_font_styles"),
        work,
    )
}
pub(in crate::processing) fn render_parts(
    input: &Value,
    result: &Value,
    tight: &Value,
    origins: &Value,
    preserve: Option<&Value>,
    work: &mut Work,
) -> Result<String, Error> {
    render_parts_with_chars(input, &input["chars"], result, tight, origins, preserve, work)
}
pub(in crate::processing) fn render_parts_with_chars(
    input: &Value,
    chars_value: &Value,
    result: &Value,
    tight: &Value,
    origins: &Value,
    preserve: Option<&Value>,
    work: &mut Work,
) -> Result<String, Error> {
    for map in [tight, origins] {
        if !map.is_null() && !map.is_object() {
            return Err(invalid());
        }
        if map
            .as_object()
            .is_some_and(|m| m.len() > crate::legacy_page::budget::records(20000))
        {
            return Err(limit());
        }
    }
    // 与旧入口一致：保留字体也不能绕过缺少侧映射时的原 HTML 回退。
    if [tight, origins]
        .iter()
        .any(|m| m.as_object().is_none_or(Map::is_empty))
        || ![
            "glyphs",
            "rows",
            "median_glyph_width",
            "median_glyph_height",
        ]
        .iter()
        .all(|k| result["text"].get(k).is_some())
    {
        return original(result);
    }
    let preserve = preserve.map_or(Ok(false), |b| b.as_bool().ok_or_else(invalid))?;
    let tight_index = build_side_index(tight);
    let origins_index = build_side_index(origins);
    let mut prepared = preparation::prepare_parts_with_chars(
        input,
        chars_value,
        result,
        Some(tight),
        Some(&tight_index),
        false,
        work,
    )?;
    let chars = chars_value.as_array().ok_or_else(invalid)?;
    let mut by_source: HashMap<i64, &Value> = HashMap::with_capacity(chars.len());
    for (i, c) in chars.iter().enumerate() {
        if let Some(id) = c.get("char_idx").map_or(Some(i as i64), Value::as_i64) {
            by_source.entry(id).or_insert(c);
        }
    }
    let chars_map = SourceMap::Indexed(&by_source);
    let tight_map = SourceMap::Indexed(&tight_index);
    let origins_map = SourceMap::Indexed(&origins_index);
    let mut cells = BTreeMap::new();
    let mut changed = preserve;
    for cell in prepared["cells"].as_array_mut().unwrap() {
        work.charge(
            chars.len() + tight.as_object().unwrap().len() + origins.as_object().unwrap().len(),
        )?;
        let cell_lines = std::mem::take(cell["visual_lines"].as_array_mut().unwrap());
        let cell_frac = cell["fraction_members"].take();
        let cell_glyphs = cell["glyphs"].as_array().ok_or_else(invalid)?;
        let roles = clusters::cell_roles_parts(
            cell_lines,
            &input["page_size"],
            cell_side_map_by_glyphs(tight, &tight_index, cell_glyphs),
            cell_side_map_by_glyphs(origins, &origins_index, cell_glyphs),
            cell_frac,
            work,
        )?;
        changed |= !roles.as_object().ok_or_else(invalid)?.is_empty();
        for pair in cell_glyphs.windows(2) {
            work.charge(1)?;
            let left = pair[0]["source_index"].as_i64();
            let right = pair[1]["source_index"].as_i64();
            if pair[0]["visual_row"] == pair[1]["visual_row"]
                && [left, right]
                    .iter()
                    .all(|&id| source_value(&roles, id).is_none_or(|r| r == "body"))
            {
                if let (Some(l), Some(r)) = (chars_map.get(left), chars_map.get(right)) {
                    let l_idx = l["char_idx"]
                        .as_i64()
                        .or_else(|| l["char_idx"].as_bool().map(i64::from));
                    let r_idx = r["char_idx"]
                        .as_i64()
                        .or_else(|| r["char_idx"].as_bool().map(i64::from));
                    changed |= spatial::tight_with_side(
                        l,
                        tight_map.get(l_idx),
                        origins_map.get(l_idx),
                        r,
                        tight_map.get(r_idx),
                        origins_map.get(r_idx),
                    );
                }
            }
        }
        let cell_preserve = preserve || super::internal_style_contrast(cell_glyphs, chars_map);
        changed |= cell_preserve;
        let row_k = cell["row"].as_i64().unwrap();
        let col_k = cell["col"].as_i64().unwrap();
        cells.insert((row_k, col_k), (cell["glyphs"].take(), roles, cell_preserve));
    }
    if !changed {
        return original(result);
    }
    table_native_candidate::render_with(result, |cell| {
        let key = (cell["row"].as_i64().unwrap(), cell["col"].as_i64().unwrap());
        let (glyphs, roles, cell_preserve) = cells.get(&key).ok_or_else(invalid)?;
        work.charge(
            chars.len() + tight.as_object().unwrap().len() + origins.as_object().unwrap().len(),
        )?;
        render_cell_parts_with_work(
            CellRender {
                cell,
                glyphs,
                median_height: &result["text"]["median_glyph_height"],
                roles,
                chars: chars_map,
                tight: tight_map,
                origins: origins_map,
                preserve: Some(&Value::Bool(*cell_preserve)),
                possible: None,
            },
            work,
        )
    })
}
pub fn recover(v: &Value) -> Result<Value, Error> {
    recover_storage(std::borrow::Cow::Borrowed(v))
}
/// Production owns its assembled request; avoid cloning full page geometry again.
pub(crate) fn recover_owned(v: Value) -> Result<Value, Error> {
    recover_storage(std::borrow::Cow::Owned(v))
}
/// 生产规则表入口：直接借用 `g["chars"]` / `tight_bboxes` / `origins`，避免全页字符级深拷贝。
pub(crate) fn recover_borrowed(g: &Value, bbox: &Value, angle: Value) -> Result<Value, Error> {
    let profile = std::env::var_os("RAPIDDOC_PROFILE").is_some();
    let t0 = std::time::Instant::now();
    let meta = json!({
        "page_size": g["page_size"],
        "drawing_lines": g["drawing_lines"],
        "rectangles": g["rectangles"],
        "table_bbox": bbox,
        "angle": angle,
    });
    let mut work = Work(0);
    let result = match table_native_engine::recover_parts_with_work(&meta, &g["chars"], &mut work) {
        Ok(result) => result,
        Err(error) => {
            return Ok(
                json!({"recovery_error":{"code":error.code.as_str(),"message":error.message}}),
            );
        }
    };
    let t_engine = t0.elapsed().as_secs_f64();
    if result.is_null() {
        return Ok(Value::Null);
    }
    let t1 = std::time::Instant::now();
    let content = render_parts_with_chars(
        &meta,
        &g["chars"],
        &result,
        &g["tight_bboxes"],
        &g["origins"],
        None,
        &mut work,
    )?;
    if profile {
        eprintln!(
            "RAPIDDOC_PROFILE table_native_recovery_split engine={:.4}s render={:.4}s",
            t_engine,
            t1.elapsed().as_secs_f64()
        );
    }
    Ok(json!({"content":content,"result":result}))
}
fn recover_storage(mut v: std::borrow::Cow<'_, Value>) -> Result<Value, Error> {
    validate_tree(&v)?;
    let mut work = Work(0);
    let result = match table_native_engine::recover_with_work(&v["table_input"], &mut work) {
        Ok(result) => result,
        Err(error) => {
            return Ok(
                json!({"recovery_error":{"code":error.code.as_str(),"message":error.message}}),
            );
        }
    };
    if result.is_null() {
        return Ok(Value::Null);
    }
    let request = v.to_mut();
    request["result"] = result;
    let content = render_with_work(request, &mut work)?;
    let result = request["result"].take();
    Ok(json!({"content":content,"result":result}))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn corpus() -> Value {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../build/migration/native-table-materialization.json");
        serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
    }
    #[cfg_attr(not(feature = "migration-tests"), ignore = "migration: external Python references")]
    #[test]
    fn old_complete_table_materialization() {
        let f = corpus();
        let f = crate::current_python::current("native-table-materialization", f);
        for c in f["renders"].as_array().unwrap() {
            assert_eq!(
                render(&c["request"]).unwrap_or_else(|e| panic!("{}: {e}", c["label"])),
                c["expected"].as_str().unwrap(),
                "{}",
                c["label"]
            );
        }
        for c in f["recoveries"].as_array().unwrap() {
            assert_eq!(
                recover(&c["request"]).unwrap_or_else(|e| panic!("{}: {e}", c["label"])),
                c["expected"],
                "{}",
                c["label"]
            );
        }
        for c in f["real"].as_array().unwrap() {
            assert_eq!(recover(&c["request"]).unwrap(), c["expected"]);
        }
    }
    #[test]
    fn materialization_does_not_reset_work_or_wrap_render_errors() {
        let v = &json!({
            "preserve_font_styles": true,
            "tight_bboxes": {"0": [1,1,8,8]}, "origins": {"0": [1,8]},
            "table_input": {"page_size": [80,80], "table_bbox": [0,0,40,40],
                "angle": 0, "chars": [], "drawing_lines": [
                    {"orientation": "horizontal", "bbox": [0,0,40,1], "width": 1}
                ]},
            "result": {"html": "<table></table>", "cells": [{"row":0, "col":0, "bbox": [0,0,40,40], "source_char_indices": []}],
                "text": {"glyphs": [], "rows": [], "median_glyph_width": 6, "median_glyph_height": 10}}
        });
        assert_eq!(
            render_with_work(v, &mut Work(9_999_999)).unwrap_err().code,
            rapiddoc_core::ErrorCode::ResourceLimit
        );
        let v = json!({"table_input":{}});
        assert_eq!(
            recover(&v).unwrap()["recovery_error"]["code"],
            "invalid_input"
        );
    }
}
