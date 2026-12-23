//! PDF operations shared by the synchronous SDK and browser Workers.
//! The PDFium backend is selected by rapiddoc-pdf at compile time.
use crate::processing::{native_adapter, table_native_rule, table_native_text};
use crate::pdf_flow::Route;
use rapiddoc_core::{Error, ErrorCode, Limits};
use rapiddoc_pdf::{classification, legacy_chars, original_images, render};
use serde_json::{json, Value};
use std::{ops::Range, path::Path};

#[path = "pipeline/columns.rs"]
pub(crate) mod columns;
pub const DEFAULT_BATCH: usize = 64;
pub const DEFAULT_DPI: f64 = 200.;

pub struct PdfSource<'a> {
    library: &'a Path,
    data: &'a [u8],
    limits: Limits,
}

impl<'a> PdfSource<'a> {
    pub fn new(library: &'a Path, data: &'a [u8]) -> Self {
        Self {
            library,
            data,
            limits: Limits::pdf_host(),
        }
    }

    pub fn page_count(&self) -> Result<usize, Error> {
        rapiddoc_pdf::page_count(self.library, self.data, None, &self.limits)
    }

    pub fn windows(range: Range<usize>, size: usize) -> impl Iterator<Item = Range<usize>> {
        let end = range.end;
        range
            .step_by(size.max(1))
            .map(move |start| start..end.min(start.saturating_add(size.max(1))))
    }

    pub fn classify(&self, range: Range<usize>) -> Value {
        classification::classify(self.library, self.data, range.start, Some(range.end))
    }

    pub(crate) fn route(&self, range: Range<usize>) -> (Route, Option<String>) {
        let result = self.classify(range);
        (Route::from_method(result["method"].as_str()), result["error"].as_str().map(str::to_owned))
    }

    #[cfg(target_arch = "wasm32")]
    pub fn routes(&self, range: Range<usize>) -> Vec<Route> {
        let mut routes = Vec::with_capacity(range.len());
        for window in Self::windows(range, DEFAULT_BATCH) {
            let count = window.len();
            routes.extend(std::iter::repeat_n(self.route(window).0, count));
        }
        routes
    }

    pub fn classify_windows(&self, range: Range<usize>) -> Result<Value, Error> {
        let len = range.len();
        let mut windows = PdfSource::windows(range, DEFAULT_BATCH);
        let mut result = self.classify(windows.next().ok_or_else(crate::legacy_page::invalid)?);
        let mut methods = vec![result["method"].clone(); len.min(DEFAULT_BATCH)];
        for window in windows {
            let len = window.len();
            let route = self.classify(window);
            methods.extend(std::iter::repeat_n(route["method"].clone(), len));
        }
        result["methods"] = json!(methods);
        Ok(result)
    }

    pub fn text(&self, index: usize) -> Result<Value, Error> {
        let facts =
            legacy_chars::read_page(self.library, self.data, index, None, true, &self.limits)?;
        serde_json::to_value(facts).map_err(|e| Error {
            code: ErrorCode::InvalidInput,
            message: e.to_string(),
        })
    }

    pub fn render(
        &self,
        index: usize,
        dpi: f64,
        transient: bool,
    ) -> Result<(render::RenderedPage, Vec<u8>), Error> {
        render::render_pipeline_page(
            self.library,
            self.data,
            index,
            dpi,
            16_000_000,
            None,
            &self.limits,
            transient,
        )
    }

    /// Consume prefiltered layout regions once for both column and table recovery.
    pub fn analyze_page(
        &self,
        index: usize,
        scale: f64,
        regions: Value,
        tables_enabled: bool,
    ) -> Result<Value, Error> {
        crate::legacy_page::with_host_page_budget(|| {
            if !scale.is_finite() || scale <= 0. {
                return Err(crate::legacy_page::invalid());
            }
            let mut model = crate::processing::convert(&json!({
                "regions":regions, "layout_shape_mode":"rect",
                "filter_overlaps":false, "preserve_v4_regions":true
            }))?;
            let native = self.text_with_layout(index, scale, &model)?;
            let mut result = json!({"tables":{}, "table_tokens":{}});
            if tables_enabled && native["blocks"].as_array().is_some_and(|b| !b.is_empty()) {
                if let Some(dets) = model["layout_dets"].as_array_mut() {
                    for det in dets {
                        det["bbox"] = json!(crate::processing::rect(det)?);
                    }
                }
                match self.rule_tables(index, scale, &model) {
                    Ok(tables) => result = tables,
                    Err(error) => result["table_error"] = Value::String(error.message),
                }
            }
            result["native"] = native;
            Ok(result)
        })
    }

    fn text_with_layout(&self, index: usize, scale: f64, model: &Value) -> Result<Value, Error> {
        let mut facts = self.text(index)?;
        columns::separate(&mut facts, model, scale);
        Ok(facts)
    }

    /// Return accepted detections keyed by layout order. Unresolved regions remain model jobs.
    fn rule_tables(&self, index: usize, scale: f64, model: &Value) -> Result<Value, Error> {
        let dets = model["layout_dets"]
            .as_array()
            .ok_or_else(crate::legacy_page::invalid)?;
        let mut results = json!({"tables":{}, "table_tokens":{}});
        if !dets.iter().any(|d| d["original_label"] == "table") {
            return Ok(results);
        }
        let images = original_images::extract(
            self.library,
            self.data,
            index,
            None,
            &original_images::Config {
                render: false,
                ..Default::default()
            },
            &Limits::pdf_host(),
        )?
        .images
        .into_iter()
        .map(|image| json!({"bbox":image.bbox}))
        .collect::<Vec<_>>();
        let (formulas, checkboxes) = table_native_rule::obstacles(dets);
        let mut geometry = None;
        for table in dets.iter().filter(|d| d["original_label"] == "table") {
            let plan = table_native_rule::plan(&json!({
                "table":table,"scale":scale,"has_source_pdf":true,"images":images,
                "formulas":formulas, "checkboxes":checkboxes
            }))?;
            if geometry.is_none() {
                geometry = Some(native_adapter::prepare_table_page(
                    self.library,
                    self.data,
                    index,
                    None,
                )?);
            }
            let g = geometry.as_ref().unwrap();
            let order = table["original_order"].to_string();
            let bbox = &plan["table_bbox"];
            if plan["attempt"] == true {
                if let Ok(result) = table_native_rule::recover(
                    g, bbox, table, table_native_rule::DEFAULT_THRESHOLD,
                ) {
                    if crate::region_flow::accepted_table(&result) {
                        results["tables"][order] = result["table"].clone();
                        continue;
                    }
                }
            }
            // A rejected rule can still supply native text for the model.
            // Keep DocVortex's column boundaries and convert local points to crop pixels.
            let mut input = json!({"chars":g["chars"], "table_bbox":bbox});
            if let Ok(angle) = native_adapter::direction(&input) {
                if angle != 0 {
                    continue;
                }
                input["angle"] = angle;
                if let Ok(Some(text)) = table_native_text::prepare(&input) {
                    let tokens = text.rows.into_iter().flat_map(|row| row.tokens)
                        .map(|t| json!({"text": t.text, "bbox": t.bbox.map(|n| n * scale)}))
                        .collect::<Vec<_>>();
                    results["table_tokens"][order] = Value::Array(tokens);
                }
            }
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn batches_keep_original_indices() {
        assert_eq!(
            PdfSource::windows(7..137, DEFAULT_BATCH).collect::<Vec<_>>(),
            [7..71, 71..135, 135..137]
        );
        assert_eq!(PdfSource::windows(7..7, DEFAULT_BATCH).count(), 0);
    }
}
