//! Production PDF model scheduling. No language-runtime objects or callbacks for algorithms.
use rapiddoc_core::{Error, ErrorCode, Limits, PageRange};
use rapiddoc_inference::registry::{Descriptor, Models};
use rapiddoc_pdf::pagination::{PagePaginationMapping, PaginationStrategy};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::Arc,
};
mod coverage;
mod export;
mod native_formula_number;
mod ocr;
mod orientation;
use crate::pdf_source::{columns, PdfSource};
use crate::region_flow::Region;
use crate::pdf_flow::{PageFlow, Recovery, Route, Step, Task};
pub(crate) mod recovery;
pub(crate) mod seals;
mod table_fallback;
mod table_evidence;
mod tables;
pub(crate) use tables::standalone_lynxtsr;
mod table_recovery;
mod table_formula;
mod schedule;
type Images = BTreeMap<String, Arc<Vec<u8>>>;
#[derive(Default, Clone)]
struct Timings(BTreeMap<&'static str, (std::time::Duration, usize)>);
impl Timings {
    fn duration(&self, stage: &str) -> std::time::Duration {
        self.0.get(stage).map(|v| v.0).unwrap_or_default()
    }
    fn since(&self, base: &Self, stage: &str) -> f64 {
        self.duration(stage)
            .saturating_sub(base.duration(stage))
            .as_secs_f64()
    }
    fn phase(
        &mut self,
        stage: &'static str,
        start: std::time::Instant,
        loading: std::time::Duration,
        items: usize,
    ) {
        let entry = self.0.entry(stage).or_default();
        entry.0 += start.elapsed().saturating_sub(loading);
        entry.1 += items;
    }
    fn add(&mut self, stage: &'static str, start: std::time::Instant, items: usize) {
        let entry = self.0.entry(stage).or_default();
        entry.0 += start.elapsed();
        entry.1 += items;
    }
    fn rows(&self) -> Vec<Value> {
        self.0.iter().map(|(stage,(elapsed,items))|json!({"stage":stage,"seconds":elapsed.as_secs_f64(),"items":items})).collect()
    }
}
type Resolver<'a> = dyn FnMut(&str) -> Result<Descriptor, Error> + 'a;
#[derive(Clone)]
pub struct Engine {
    models: Models,
}
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum DisabledMode {
    Text,
    Image,
    Both,
}
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Request {
    pub start_page: usize,
    pub end_page: Option<usize>,
    pub clamp_page_range: bool,
    pub window: usize,
    pub dpi: f64,
    pub native_text: bool,
    pub auto_classify: bool,
    pub formula_enabled: bool,
    pub formula_pdf_fastpath: bool,
    pub formula_pdf_only: bool,
    pub formula_disabled_mode: DisabledMode,
    pub table_disabled_mode: DisabledMode,
    pub pipeline_parallel: bool,
    pub formula_batch_size: usize,
    pub table_enabled: bool,
    pub table_formula_enabled: bool,
    pub seal_enabled: bool,
    pub doc_orientation_classify: bool,
    pub page_rectification: bool,
    pub layout_shape: String,
    pub layout_model_type: String,
    pub rule_table_engine: String,
    pub threshold: f32,
    pub docvortex_mode: String,
    pub docvortex_layout_diagnostics: bool,
    pub docvortex_min_text_coverage: f64,
    pub native_only: bool,
    pub lang: Option<String>,
    pub use_det_mode: String,
    pub table_variant: String,
    pub fallback_table_variant: Option<String>,
    pub fallback_to_text: bool,
    pub fallback_text_loss_threshold: f64,
    pub use_rule_table: bool,
    pub use_compare_table: bool,
    pub cls_conf_threshold: f64,
    pub rule_table_score_threshold: f64,
    pub table_force_ocr: bool,
    pub lynxtsr_ocr_refine: bool,
    pub extract_original_image: bool,
    pub image_ocr: bool,
    pub extract_original_image_iou_thresh: f64,
    pub markdown_ignore_labels: Option<Vec<String>>,
    pub geos_library: Option<PathBuf>,
    pub crop_sampling: rapiddoc_inference::crop::Sampling,
}
impl Request {
    pub(crate) fn uses_layout_orientation(&self) -> bool {
        self.page_rectification
            && self.layout_model_type == "pp_doclayoutv4"
            && self.docvortex_mode == "off"
    }
}
impl Default for Request {
    fn default() -> Self {
        Self {
            start_page: 0,
            end_page: None,
            clamp_page_range: false,
            window: 16,
            dpi: 200.,
            native_text: true,
            auto_classify: false,
            formula_enabled: true,
            formula_pdf_fastpath: true,
            formula_pdf_only: false,
            formula_disabled_mode: DisabledMode::Text,
            table_disabled_mode: DisabledMode::Text,
            pipeline_parallel: false,
            formula_batch_size: 1,
            table_enabled: true,
            table_formula_enabled: true,
            seal_enabled: true,
            doc_orientation_classify: false,
            page_rectification: true,
            layout_shape: "auto".into(),
            layout_model_type: "pp_doclayoutv4".into(),
            rule_table_engine: "docvortex".into(),
            threshold: 0.3,
            docvortex_mode: "off".into(),
            docvortex_layout_diagnostics: false,
            docvortex_min_text_coverage: 0.,
            native_only: false,
            lang: Some("ch".into()),
            use_det_mode: "auto".into(),
            table_variant: "lynxtsr".into(),
            fallback_table_variant: None,
            fallback_to_text: false,
            fallback_text_loss_threshold: 0.2,
            use_rule_table: true,
            use_compare_table: false,
            cls_conf_threshold: 0.9,
            rule_table_score_threshold: 0.9,
            table_force_ocr: false,
            lynxtsr_ocr_refine: true,
            extract_original_image: false,
            image_ocr: false,
            extract_original_image_iou_thresh: 0.9,
            markdown_ignore_labels: None,
            geos_library: None,
            crop_sampling: Default::default(),
        }
    }
}
#[derive(Serialize)]
pub struct Progress<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub elapsed_seconds: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total: Option<usize>,
    pub stage: &'a str,
    pub page_index: Option<usize>,
    pub detail: Option<String>,
}
impl<'a> Progress<'a> {
    fn elapsed(mut self, seconds: f64) -> Self {
        self.elapsed_seconds = Some(seconds);
        self
    }
    fn items(stage: &'a str, completed: usize, total: usize) -> Self {
        Self {
            stage,
            completed: Some(completed),
            elapsed_seconds: None,
            total: Some(total),
            page_index: None,
            detail: None,
        }
    }
}
pub struct Output {
    pub metadata: Value,
    pub assets: Vec<crate::legacy_page::assets::Asset>,
}
pub(super) struct Page {
    index: usize,
    flow: PageFlow,
    native_text: bool,
    facts: Value,
    image: rapiddoc_pdf::render::RenderedPage,
    rendered_pixels: Option<crate::legacy_page::assets::Pixels>,
    original_image: Option<rapiddoc_pdf::render::RenderedPage>,
    orientation_label: Option<String>,
    layout_rotated: bool,
    rule_layout: bool,
    plan: Value,
    images: Images,
    formula_pixels: BTreeMap<String, rapiddoc_core::pillow_resize::Rgb>,
    formula_numbers: BTreeMap<String, (String, rapiddoc_core::pillow_resize::Rgb)>,
    formula_rotated: BTreeSet<String>,
    formula_prose: Vec<[f64; 4]>,
    table_formula_probes: BTreeMap<usize, (Value, String)>,
    recognition_pixels: BTreeMap<String, rapiddoc_inference::recognition_batch::Image>,
    recovered_recognition_keys: BTreeSet<String>,
    ocr_model_prefix: usize,
}

#[cfg(test)]
mod pagination_tests {
    use super::*;

    #[test]
    fn uses_original_page_index_and_keeps_explicit_override() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let data = std::fs::read(root.join("tests/migration/inputs/pdf_mixed.pdf")).unwrap();
        let library = std::env::var_os("RAPIDDOC_PDFIUM_LIBRARY")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.join(".venv/Lib/site-packages/pypdfium2_raw/pdfium.dll"));
        let mappings: Vec<_> = [
            PaginationStrategy::Passthrough,
            PaginationStrategy::Passthrough,
            PaginationStrategy::ExtractImage,
        ]
        .into_iter()
        .enumerate()
        .map(|(index, strategy)| PagePaginationMapping {
            output_page_index: index,
            source_page_index: index,
            source_y_range_pt: [0., 841.89],
            strategy,
        })
        .collect();
        assert_eq!(
            classify_prepared_pages(&library, &data, &mappings, &mut |_| Ok(())).unwrap(),
            vec![true, false, false]
        );
        assert!(classify_native_text(&library, &data, 2, 3, &mut |_| Ok(())).unwrap());
        for (auto, expected) in [(true, "(3-3, ocr)"), (false, "(3-3, txt)")] {
            let request = Request {
                start_page: 2,
                end_page: Some(3),
                auto_classify: auto,
                native_text: true,
                ..Default::default()
            };
            let stop = Engine::new(BTreeMap::new())
                .parse_with_pagination(
                    &library,
                    &data,
                    &request,
                    Some(&mappings),
                    &mut |_| panic!("should stop before loading models"),
                    &mut |event| {
                        if event.stage == "batch" {
                            assert!(event.detail.unwrap().ends_with(expected));
                            return Err(error("stop after routing"));
                        }
                        Ok(())
                    },
                )
                .err()
                .expect("progress cancellation did not propagate");
            assert_eq!(stop.message, "stop after routing");
        }
    }
}
#[derive(Default)]
struct RecognitionMemory {
    images: usize,
    pixels: usize,
}
pub(super) fn error(message: impl ToString) -> Error {
    Error {
        code: ErrorCode::InvalidInput,
        message: message.to_string(),
    }
}
fn transfer_page_data(request: &mut Value, mut plan: Value, facts: Option<Value>) {
    if let Some(model) = plan.get_mut("model") {
        request["model"] = model.take();
    }
    if let Some(facts) = facts {
        request["native_page"] = facts;
    }
}

#[test]
fn page_transfer_preserves_nested_values_and_reuses_buffers() {
    let plan = json!({"model": {"layout_dets": [{"text": "hello", "score": -0.0}]}});
    let facts = json!({"size": [10.5, 20.0], "lines": ["sample"]});
    let expected = json!({"model": plan["model"], "native_page": facts});
    let objects = plan["model"]["layout_dets"].as_array().unwrap().as_ptr();
    let lines = facts["lines"].as_array().unwrap().as_ptr();
    let mut request = json!({"model": null});
    transfer_page_data(&mut request, plan, Some(facts));
    assert_eq!(request, expected);
    assert_eq!(request["model"]["layout_dets"].as_array().unwrap().as_ptr(), objects);
    assert_eq!(request["native_page"]["lines"].as_array().unwrap().as_ptr(), lines);
    let mut empty = json!({"model": null});
    transfer_page_data(&mut empty, json!({}), None);
    assert_eq!(empty, json!({"model": null}));
}

pub(super) fn value<T: Serialize>(v: &T) -> Result<Value, Error> {
    serde_json::to_value(v).map_err(error)
}
// Explicit developer capture only; no inputs or intermediate pages are saved by default.
pub(super) fn parity_trace(name: &str, data: &Value) -> Result<(), Error> {
    if let Some(folder) = std::env::var_os("RAPIDDOC_PARITY_TRACE") {
        let folder = PathBuf::from(folder);
        std::fs::create_dir_all(&folder).map_err(error)?;
        std::fs::write(folder.join(name), serde_json::to_vec(data).map_err(error)?)
            .map_err(error)?;
    }
    Ok(())
}
/// Preserve the former JSON bridge's FP32 promotion wherever its exact decimal
/// values are part of the legacy geometry contract. Full masks never use this.
pub(super) fn wire<T: Serialize>(v: &T) -> Result<Value, Error> {
    serde_json::from_str(&serde_json::to_string(v).map_err(error)?).map_err(error)
}
pub(super) fn op(name: &str, v: Value) -> Result<Value, Error> {
    crate::operations::run(name, v)
}
pub(super) fn array(v: &Value) -> Result<&Vec<Value>, Error> {
    v.as_array().ok_or_else(|| error("Expected pipeline array"))
}
pub(super) fn image<'a>(images: &'a Images, key: &Value) -> Result<&'a Arc<Vec<u8>>, Error> {
    images
        .get(key.as_str().ok_or_else(|| error("Invalid image key"))?)
        .ok_or_else(|| error("Pipeline image is missing"))
}

fn classify_native_text(
    library: &Path,
    data: &[u8],
    first: usize,
    last: usize,
    progress: &mut dyn FnMut(Progress<'_>) -> Result<(), Error>,
) -> Result<bool, Error> {
    let (route, reason) = PdfSource::new(library, data).route(first..last);
    if let Some(reason) = reason {
        progress(Progress {
            completed: None,
            elapsed_seconds: None,
            total: None,
            stage: "classification_fallback",
            page_index: Some(first),
            detail: Some(reason),
        })?;
    }
    Ok(route == Route::Native)
}

fn classify_prepared_pages(
    library: &Path,
    data: &[u8],
    mappings: &[PagePaginationMapping],
    progress: &mut dyn FnMut(Progress<'_>) -> Result<(), Error>,
) -> Result<Vec<bool>, Error> {
    mappings
        .iter()
        .map(|mapping| {
            let index = mapping.output_page_index;
            match mapping.strategy {
                PaginationStrategy::RenderPage | PaginationStrategy::ExtractImage => Ok(false),
                PaginationStrategy::Passthrough | PaginationStrategy::VectorSplit => {
                    classify_native_text(library, data, index, index + 1, progress)
                }
            }
        })
        .collect()
}
impl Engine {
    pub fn retain_model_roles(&mut self, roles: &[&str]) {
        self.models.retain_roles(roles);
    }

    pub fn warmup_models(
        &mut self,
        roles: &[&str],
        resolve: &mut Resolver<'_>,
    ) -> Result<(), Error> {
        for &role in roles {
            self.models.with_lazy(role, resolve, |_| Ok(()))?;
        }
        Ok(())
    }
    pub fn loaded_model_roles(&self) -> Vec<String> {
        self.models.loaded_roles()
    }
    pub fn new(models: BTreeMap<String, Descriptor>) -> Self {
        Self {
            models: Models::new(models),
        }
    }
    pub fn parse(
        &mut self,
        library: &Path,
        data: &[u8],
        request: &Request,
        resolve: &mut Resolver<'_>,
        progress: &mut dyn FnMut(Progress<'_>) -> Result<(), Error>,
    ) -> Result<Output, Error> {
        self.parse_with_pagination(library, data, request, None, resolve, progress)
    }
    pub(crate) fn parse_with_pagination(
        &mut self,
        library: &Path,
        data: &[u8],
        request: &Request,
        mappings: Option<&[PagePaginationMapping]>,
        resolve: &mut Resolver<'_>,
        progress: &mut dyn FnMut(Progress<'_>) -> Result<(), Error>,
    ) -> Result<Output, Error> {
        crate::legacy_page::with_host_page_budget(|| {
            rapiddoc_inference::crop::with_sampling(request.crop_sampling, || {
                self.parse_inner(library, data, request, mappings, resolve, progress)
            })
        })
    }
    fn parse_inner(
        &mut self,
        library: &Path,
        data: &[u8],
        r: &Request,
        mappings: Option<&[PagePaginationMapping]>,
        resolve: &mut Resolver<'_>,
        progress: &mut dyn FnMut(Progress<'_>) -> Result<(), Error>,
    ) -> Result<Output, Error> {
        if r.layout_model_type == "pp_doclayout_plus_l" {
            return Err(Error{code:ErrorCode::Unsupported,message:"Plus-L detection is available; complete PDF parsing requires the deferred XY-cut reading order. Use pp_doclayoutv4, pp_doclayoutv3 or pp_doclayoutv2 for PDF parsing.".into()});
        }
        if r.window == 0
            || r.window > rapiddoc_core::resources::limit(256)
            || r.formula_batch_size == 0
            || !r.dpi.is_finite()
            || !(1. ..=600.).contains(&r.dpi)
            || !matches!(r.docvortex_mode.as_str(), "off" | "rule")
            || r.native_only && r.docvortex_mode == "off"
            || !(0. ..=1.).contains(&r.docvortex_min_text_coverage)
            || !r.threshold.is_finite()
            || !(0. ..=1.).contains(&r.threshold)
            || ![
                r.cls_conf_threshold,
                r.fallback_text_loss_threshold,
                r.rule_table_score_threshold,
                r.extract_original_image_iou_thresh,
            ]
            .iter()
            .all(|v| v.is_finite() && (0. ..=1.).contains(v))
            || !matches!(r.use_det_mode.as_str(), "auto" | "txt" | "ocr")
            || !matches!(r.layout_shape.as_str(), "auto" | "rect" | "poly" | "quad")
            || !matches!(
                r.layout_model_type.as_str(),
                "pp_doclayoutv4" | "pp_doclayoutv3" | "pp_doclayoutv2" | "pp_doclayout_plus_l" | "docvortex_rule"
            )
            || !matches!(r.rule_table_engine.as_str(), "docvortex" | "docvortex_ocr")
            || r.fallback_table_variant.as_deref().is_some_and(|v| {
                !matches!(
                    v,
                    "unet" | "slanet-plus" | "unet-slanet-plus" | "unet-table-transformer" | "table-transformer" | "lynxtsr"
                )
            })
            || !matches!(
                r.table_variant.as_str(),
                "unet"
                    | "slanet-plus"
                    | "unet-slanet-plus"
                    | "unet-table-transformer"
                    | "table-transformer"
                    | "lynxtsr"
            )
        {
            return Err(error("Invalid PDF pipeline options"));
        }
        let mut timings = Timings::default();
        let profiling = std::env::var("RAPIDDOC_PROFILE").as_deref() == Ok("1");
        let pipeline_start = std::time::Instant::now();
        let initialization_base = self.models.initialization_time();
        let source = PdfSource::new(library, data);
        let count = source.page_count()?;
        if profiling {
            timings.add("pdf_open", pipeline_start, 1);
        }
        if mappings.is_some_and(|items| {
            items.len() != count
                || items
                    .iter()
                    .enumerate()
                    .any(|(i, m)| m.output_page_index != i)
        }) {
            return Err(error("Expected one ordered pagination mapping per output page"));
        }
        progress(Progress {
            stage: "document_opened",
            detail: None,
            total: Some(count),
            elapsed_seconds: None,
            completed: None,
            page_index: None,
        })?;
        let mut normalized;
        let r = if r.clamp_page_range {
            if r.start_page >= count && count > 0 {
                return Err(error("start_page exceeds source page count"));
            }
            normalized = r.clone();
            normalized.end_page = Some(r.end_page.unwrap_or(count).min(count));
            &normalized
        } else {
            r
        };
        let range = PageRange {
            start: r.start_page,
            end: r.end_page,
        }
        .resolve(count)?;
        let mut all_pages = vec![];
        let mut layout_rotations = BTreeMap::new();
        let mut assets = Vec::<crate::legacy_page::assets::Asset>::new();
        let mut asset_indices = BTreeMap::<String, usize>::new();
        let mut native_routes = vec![];
        let mut layout_routes = vec![];
        let mut text_routes = vec![];
        for window in PdfSource::windows(range.clone(), r.window) {
            let (first, last) = (window.start, window.end);
            let batch_base = timings.clone();
            // Bound the extra live memory across the entire page window.
            let mut rgb_budget = 48_000_000usize;
            let classify_start = std::time::Instant::now();
            // Keep the existing window classification for inputs without pagination metadata.
            let (batch_native_text, page_modes) = match (r.auto_classify, mappings) {
                (true, Some(items)) => (
                    r.native_text,
                    Some(classify_prepared_pages(
                        library,
                        data,
                        &items[first..last],
                        progress,
                    )?),
                ),
                (true, None) => (
                    classify_native_text(library, data, first, last, progress)?,
                    None,
                ),
                (false, _) => (r.native_text, None),
            };
            if profiling {
                timings.add("pdf_classification", classify_start, last - first);
            }
            let batch_mode = if let Some(modes) = &page_modes {
                match modes.iter().filter(|&&native| native).count() {
                    0 => "ocr",
                    n if n == modes.len() => "txt",
                    _ => "mixed",
                }
            } else if batch_native_text {
                "txt"
            } else {
                "ocr"
            };
            let mut pages = vec![];
            progress(Progress {
                completed: None,
                elapsed_seconds: None,
                total: None,
                stage: "batch",
                page_index: None,
                detail: Some(format!(
                    "Batch {}/{}: {} pages/{} pages ({}-{}, {})",
                    (first - range.start) / r.window + 1,
                    range.len().div_ceil(r.window),
                    last - first,
                    range.len(),
                    first + 1,
                    last,
                    batch_mode
                )),
            })?;
            let native_started = std::time::Instant::now();
            progress(Progress::items("layout", 0, last - first).elapsed(0.))?;
            let native = if r.docvortex_mode != "off" && !(first..last).is_empty() {
                progress(Progress {
                    completed: None,
                    elapsed_seconds: None,
                    total: None,
                    stage: "native_analysis",
                    page_index: Some(first),
                    detail: Some(format!("pages {}-{} of {}", first + 1, last, count)),
                })?;
                match crate::legacy_model::native_pdf_document::predict_range(
                    library,
                    data,
                    None,
                    16_000_000,
                    PageRange {
                        start: first,
                        end: Some(last),
                    },
                ) {
                    Ok(mut v) => Some(v["pages"].take()),
                    Err(e) if !r.native_only => {
                        progress(Progress {
                            completed: None,
                            elapsed_seconds: None,
                            total: None,
                            stage: "layout_fallback",
                            page_index: None,
                            detail: Some(e.to_string()),
                        })?;
                        None
                    }
                    Err(e) => return Err(e),
                }
            } else {
                None
            };
            if r.docvortex_mode != "off" {
                timings.add("native_analysis", native_started, last - first);
            }
            for index in first..last {
                let native_text = page_modes
                    .as_ref()
                    .map_or(batch_native_text, |modes| modes[index - first]);
                if page_modes.is_some() {
                    text_routes.push(json!({
                        "page_index": index,
                        "method": if native_text { "txt" } else { "ocr" },
                    }));
                }
                progress(Progress {
                    completed: None,
                    elapsed_seconds: None,
                    total: None,
                    stage: "render",
                    page_index: Some(index),
                    detail: None,
                })?;
                let phase_started = std::time::Instant::now();
                let mut facts = source.text(index)?;
                if profiling {
                    timings.add("pdf_chars", phase_started, 1);
                }
                let (mut rendered, mut pixels) = source.render(index, r.dpi, last - first == 1)?;
                timings.add("render", phase_started, 1);
                let mut original_image = None;
                let mut orientation_label = None;
                if r.doc_orientation_classify && !r.uses_layout_orientation() {
                    progress(
                        Progress::items("orientation", index - first, last - first)
                            .elapsed(timings.since(&batch_base, "orientation")),
                    )?;
                    progress(Progress {
                        completed: None,
                        elapsed_seconds: None,
                        total: None,
                        stage: "orientation",
                        page_index: Some(index),
                        detail: None,
                    })?;
                    let started = std::time::Instant::now();
                    let loading = self.models.initialization_time();
                    let label = if rendered.height as f64 / rendered.width as f64 > 1.2 {
                        self.models
                            .with_lazy("orientation", resolve, |m| {
                                m.classify_orientation_png(&rendered.png)
                            })?
                            .rotation_degrees
                            .to_string()
                    } else {
                        "0".to_owned()
                    };
                    if matches!(label.as_str(), "90" | "270") {
                        let rotated = orientation::rotate(&rendered, &label)?;
                        pixels = image::load_from_memory(&rotated.png)
                            .map_err(error)?
                            .into_rgb8()
                            .into_raw();
                        original_image = Some(std::mem::replace(&mut rendered, rotated));
                    }
                    facts["rotate_label"] = json!(label);
                    orientation_label = Some(label.clone());
                    timings.phase(
                        "orientation",
                        started,
                        self.models.initialization_time() - loading,
                        1,
                    );
                    progress(
                        Progress::items("orientation", index - first + 1, last - first)
                            .elapsed(timings.since(&batch_base, "orientation")),
                    )?;
                    progress(Progress {
                        completed: None,
                        elapsed_seconds: None,
                        total: None,
                        stage: "orientation",
                        page_index: Some(index),
                        detail: Some(format!("label={label}")),
                    })?;
                }
                let phase_started = std::time::Instant::now();
                let loading = self.models.initialization_time();
                progress(Progress {
                    completed: None,
                    elapsed_seconds: None,
                    total: None,
                    stage: "layout",
                    page_index: Some(index),
                    detail: None,
                })?;
                let mut correction = None;
                let (model, route) = self.layout(
                    &rendered,
                    &pixels,
                    &facts,
                    native.as_ref().and_then(|p| p.get(index - first)),
                    native_text,
                    r,
                    resolve,
                    &mut correction,
                )?;
                // A layout correction or orientation restore swaps the page bitmap.
                // Keep using its PNG in those cases, and for windows over budget.
                let rendered_pixels = if correction.is_none()
                    && original_image.is_none()
                    && pixels.len() <= rgb_budget
                    && rendered.png.len() <= rapiddoc_core::resources::limit(64_000_000)
                {
                    rgb_budget -= pixels.len();
                    Some(crate::legacy_page::assets::Pixels::rendered_rgb(
                        rendered.width,
                        rendered.height,
                        pixels,
                    )?)
                } else {
                    None
                };
                let layout_rotated = correction.is_some();
                if let Some((image, restore_spec, turns_label)) = correction {
                    let size = facts["size"]
                        .as_array_mut()
                        .filter(|size| size.len() == 2)
                        .ok_or_else(|| error("Invalid layout page size"))?;
                    let original_size = [
                        size[0]
                            .as_f64()
                            .ok_or_else(|| error("Invalid layout width"))?
                            as i64,
                        size[1]
                            .as_f64()
                            .ok_or_else(|| error("Invalid layout height"))?
                            as i64,
                    ];
                    match &restore_spec {
                        orientation::PageRestore::QuarterTurns(turns) => {
                            if turns % 2 != 0 {
                                size.swap(0, 1);
                            }
                        }
                        orientation::PageRestore::Homography { rect_scale, .. } => {
                            size[0] = json!((f64::from(image.width) / *rect_scale).round() as i64);
                            size[1] = json!((f64::from(image.height) / *rect_scale).round() as i64);
                        }
                    }
                    layout_rotations.insert(index, (original_size, restore_spec));
                    if turns_label != 0 {
                        facts["rotate_label"] = json!((u16::from(turns_label) * 90).to_string());
                    }
                    rendered = image;
                }
                timings.phase(
                    "layout",
                    phase_started,
                    self.models.initialization_time() - loading,
                    1,
                );
                let rule_layout = route
                    .as_ref()
                    .is_some_and(|route| route["method"] == "native");
                if native_text && !rule_layout && !layout_rotated && r.use_det_mode != "ocr"
                    && !matches!(orientation_label.as_deref(), Some("90" | "180" | "270"))
                {
                    columns::separate(&mut facts, &model, rendered.scale);
                }
                if let Some(mut route) = route {
                    route["page_index"] = json!(index);
                    layout_routes.push(route);
                }
                let formula_prose = if r.formula_enabled && native_text && rule_layout {
                    native
                        .as_ref()
                        .and_then(|p| p.get(index - first))
                        .map_or_else(Vec::new, |blocks| {
                            native_formula_number::prose_lines(blocks, rendered.width, rendered.height)
                        })
                } else {
                    Vec::new()
                };
                pages.push(Page {
                    index,
                    flow: PageFlow::after_layout(index, if native_text { Route::Native } else { Route::Ocr }),
                    native_text,
                    facts,
                    image: rendered,
                    rendered_pixels,
                    original_image,
                    orientation_label,
                    layout_rotated,
                    rule_layout,
                    plan: Value::Object([("model".into(), model)].into_iter().collect()),
                    formula_pixels: BTreeMap::new(),
                    formula_numbers: BTreeMap::new(),
                    formula_rotated: BTreeSet::new(),
                    formula_prose,
                    table_formula_probes: BTreeMap::new(),
                    recognition_pixels: BTreeMap::new(),
                    recovered_recognition_keys: BTreeSet::new(),
                    ocr_model_prefix: 0,
                    images: Images::new(),
                });
                progress(
                    Progress::items("layout", index - first + 1, last - first)
                        .elapsed(timings.since(&batch_base, "layout")),
                )?;
            }
            // Native blocks have already been converted into this window's layout.
            // Release native HTML/images before OCR, formula and table inference.
            drop(native);
            // Match BatchAnalyze's phase order within the bounded page window.
            // Keep one model active across pages instead of alternating layout,
            // formula and detection sessions for every page. Only the current
            // A small formula batch may borrow adjacent pages. Keep at most two
            // pages of formula crops, then release them before preparing more.
            let formula_window = if r.formula_batch_size > 1 { 2 } else { 1 };
            let formula_total = if r.formula_enabled {
                pages
                    .iter()
                    .map(|p| {
                        p.plan["model"]["layout_dets"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .filter(|d| Region::detection(d) == Some(Region::Formula))
                            .count()
                    })
                    .sum()
            } else {
                0
            };
            let mut formula_done = 0;
            if formula_total > 0 {
                progress(Progress::items("formula", 0, formula_total).elapsed(0.))?;
            }
            let parallel = r.pipeline_parallel && pages.len() > formula_window;
            let worker = parallel.then(|| self.clone());
            let mut prepare = |group: &mut [Page], resolve: &mut Resolver<'_>| -> Result<(), Error> {
                for page in group.iter_mut() {
                    let index = page.index;
                    let phase_started = std::time::Instant::now();
                    page.plan["page_index"] = json!(index);
                    page.plan["formula_bbox_expand_px"] = json!(2);
                    let mut crop = crate::legacy_model::crops::prepare_impl(
                        &page.plan,
                        &page.image.png,
                        page.rendered_pixels.as_ref(),
                        true,
                        r.table_variant == "lynxtsr",
                    )?;
                    rapiddoc_inference::crop_mask::apply(&crop.plan, &mut crop.images, 2)?;
                    timings.add(
                        "region_crops",
                        phase_started,
                        crop.images.len() + crop.formula_pixels.len(),
                    );
                    if !r.table_enabled {
                        crop.plan["tables"] = json!([])
                    }
                    page.plan = crop.plan;
                    page.formula_pixels = crop.formula_pixels.into_iter().collect();
                    if r.formula_enabled && page.native_text && page.rule_layout {
                        native_formula_number::prepare(page);
                    }
                    page.images = crop
                        .images
                        .into_iter()
                        .map(|(k, v)| (k, Arc::new(v)))
                        .collect();
                    if r.formula_enabled && r.table_enabled && r.table_formula_enabled {
                        self.prepare_table_formulas(page, r, resolve, &mut timings)?;
                    }
                    progress(Progress {
                        completed: None,
                        elapsed_seconds: None,
                        total: None,
                        stage: "formula",
                        page_index: Some(index),
                        detail: None,
                    })?;
                }
                let phase_started = std::time::Instant::now();
                let loading = self.models.initialization_time();
                let formula_elapsed = timings.since(&batch_base, "formula");
                if r.formula_enabled {
                    match self.formulas(
                        group,
                        library,
                        data,
                        r,
                        r.formula_batch_size,
                        r.layout_model_type == "pp_doclayoutv4",
                        resolve,
                        &mut timings,
                        &mut |done, total, seconds| {
                            progress(
                                Progress::items(
                                    "formula",
                                    formula_done + done,
                                    formula_total.max(formula_done + total),
                                )
                                .elapsed(formula_elapsed + seconds),
                            )
                        },
                    ) {
                        Err(e) if group.len() > 1 && e.code == ErrorCode::ResourceLimit => {
                            // Aggregating two otherwise valid pages must not
                            // introduce a new resource-limit failure.
                            let mut fallback_done = 0;
                            let mut fallback_seconds = 0.;
                            for page in group.iter_mut() {
                                self.formulas(
                                    std::slice::from_mut(page),
                                    library,
                                    data,
                                    r,
                                    r.formula_batch_size,
                                    r.layout_model_type == "pp_doclayoutv4",
                                    resolve,
                                    &mut timings,
                                    &mut |done, total, seconds| {
                                        progress(
                                            Progress::items(
                                                "formula",
                                                formula_done + fallback_done + done,
                                                formula_total
                                                    .max(formula_done + fallback_done + total),
                                            )
                                            .elapsed(formula_elapsed + fallback_seconds + seconds),
                                        )
                                    },
                                )?;
                                fallback_done += array(&page.plan["formulas"])?.len();
                                fallback_seconds = phase_started
                                    .elapsed()
                                    .saturating_sub(self.models.initialization_time() - loading)
                                    .as_secs_f64();
                            }
                        }
                        result => result?,
                    }
                }
                formula_done = group
                    .iter()
                    .map(|p| array(&p.plan["formulas"]).map(Vec::len))
                    .collect::<Result<Vec<_>, _>>()?
                    .into_iter()
                    .sum::<usize>()
                    + formula_done;
                for page in group.iter_mut() {
                    page.formula_pixels.clear();
                    page.formula_numbers.clear();
                }
                timings.phase(
                    "formula",
                    phase_started,
                    self.models.initialization_time() - loading,
                    if r.formula_enabled {
                        group
                            .iter()
                            .map(|page| array(&page.plan["formulas"]).map(Vec::len))
                            .collect::<Result<Vec<_>, _>>()?
                            .into_iter()
                            .sum()
                    } else {
                        0
                    },
                );
                Ok(())
            };
            if let Some(worker) = worker {
                let detected = schedule::overlap(worker, &mut pages, formula_window, r, resolve, prepare)?;
                for (stage, (duration, count)) in detected.0 {
                    let entry = timings.0.entry(stage).or_default();
                    entry.0 += duration;
                    entry.1 += count;
                }
            } else {
                for group in pages.chunks_mut(formula_window) {
                    prepare(group, resolve)?;
                }
            }
            let mut recognition_memory = RecognitionMemory::default();
            progress(Progress::items("ocr_detection", 0, pages.len()).elapsed(0.))?;
            for page in &mut pages {
                let index = page.index;
                progress(Progress {
                    completed: None,
                    elapsed_seconds: None,
                    total: None,
                    stage: "ocr_detection",
                    page_index: Some(index),
                    detail: None,
                })?;
                if !parallel {
                    self.detect_page(page, r, resolve, &mut timings, &mut recognition_memory)?;
                }
                progress(
                    Progress::items("ocr_detection", index - first + 1, last - first)
                        .elapsed(timings.since(&batch_base, "ocr_detection_and_crops")),
                )?;
                progress(Progress {
                    completed: None,
                    elapsed_seconds: None,
                    total: None,
                    stage: "page_prepared",
                    page_index: Some(index),
                    detail: Some(format!(
                        "layout={} formulas={} detections={} recognition_crops={}",
                        array(&page.plan["model"]["layout_dets"])?.len(),
                        array(&page.plan["formulas"])?.len(),
                        array(&page.plan["detect"])?.len(),
                        array(&page.plan["recognition"])?.len()
                    )),
                })?;
            }
            progress(Progress {
                completed: None,
                elapsed_seconds: None,
                total: None,
                stage: "ocr_recognition",
                page_index: None,
                detail: None,
            })?;
            let phase_started = std::time::Instant::now();
            let recognition_count = pages
                .iter()
                .map(|p| p.plan["recognition"].as_array().map(Vec::len).unwrap_or(0))
                .sum();
            self.recognize_body(&mut pages, resolve, progress)?;
            timings.add("ocr_recognition", phase_started, recognition_count);
            let mut assembled = vec![];
            let mut ocr_pages = Vec::with_capacity(last - first);
            let mut post_images = Images::new();
            let table_total = pages
                .iter()
                .map(|p| array(&p.plan["tables"]).map(Vec::len))
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .sum();
            let mut table_done = 0;
            let seal_total = if r.seal_enabled {
                pages
                    .iter()
                    .map(|p| {
                        p.plan["model"]["layout_dets"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .filter(|d| Region::detection(d) == Some(Region::Seal))
                            .count()
                    })
                    .sum()
            } else {
                0
            };
            let mut seal_done = 0;
            if table_total > 0 {
                progress(Progress::items("table", 0, table_total).elapsed(0.))?;
            }
            for mut page in pages {
                progress(Progress {
                    completed: None,
                    elapsed_seconds: None,
                    total: None,
                    stage: "table",
                    page_index: Some(page.index),
                    detail: None,
                })?;
                let phase_started = std::time::Instant::now();
                let loading = self.models.initialization_time();
                let table_elapsed = timings.since(&batch_base, "table");
                let table_count = array(&page.plan["tables"])?.len();
                let fills = self.tables(
                    library,
                    data,
                    &mut page,
                    r,
                    resolve,
                    &mut native_routes,
                    &mut timings,
                    &mut |done, _, seconds| {
                        progress(
                            Progress::items("table", table_done + done, table_total)
                                .elapsed(table_elapsed + seconds),
                        )
                    },
                )?;
                table_done += table_count;
                timings.phase(
                    "table",
                    phase_started,
                    self.models.initialization_time() - loading,
                    table_count,
                );
                if table_total > 0 {
                    progress(
                        Progress::items("table", table_done, table_total)
                            .elapsed(timings.since(&batch_base, "table")),
                    )?;
                }
                if r.seal_enabled {
                    let started = std::time::Instant::now();
                    let loading = self.models.initialization_time();
                    let seal_elapsed = timings.since(&batch_base, "seal");
                    self.seals(
                        &mut page,
                        r,
                        resolve,
                        &mut |mut event| {
                            if let Some(done) = event.completed {
                                event.completed = Some(seal_done + done);
                                event.total = Some(seal_total);
                                event.elapsed_seconds =
                                    Some(seal_elapsed + event.elapsed_seconds.unwrap_or(0.));
                            }
                            progress(event)
                        },
                        &mut timings,
                    )?;
                    timings.phase(
                        "seal",
                        started,
                        self.models.initialization_time() - loading,
                        1,
                    );
                    seal_done += page.plan["model"]["layout_dets"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter(|d| Region::detection(d) == Some(Region::Seal))
                        .count();
                    if seal_total > 0 {
                        progress(
                            Progress::items("seal", seal_done, seal_total)
                                .elapsed(timings.since(&batch_base, "seal")),
                        )?;
                    }
                }
                let recovery_start = std::time::Instant::now();
                let rotated = matches!(
                    page.orientation_label.as_deref(),
                    Some("90" | "180" | "270")
                );
                let recovery = recovery::TextRecovery::new(
                    page.native_text, r.use_det_mode == "ocr" || rotated, page.rule_layout,
                );
                page.flow.finish_text(false, |_| {
                    if recovery.body
                        || r.image_ocr
                        || !r.table_enabled
                        || !r.formula_enabled
                        || r.formula_pdf_only
                    {
                        Recovery::NeedCrops
                    } else {
                        Recovery::Complete
                    }
                });
                if page.flow.pending() == Some(Task::RecoveryCrops) {
                    self.recover_ocr_text(
                        &mut page,
                        resolve,
                        recovery.body,
                        r,
                        recovery.native,
                    )?;
                    page.flow.finish_text(false, |_| Recovery::Complete);
                }
                if let Some(label) = &page.orientation_label {
                    let original = page.original_image.as_ref().unwrap_or(&page.image);
                    orientation::restore(
                        &mut page.plan["model"],
                        label,
                        original.width,
                        original.height,
                    )?;
                }
                if let Some(original) = page.original_image.take() {
                    page.image = original;
                }
                if page.flow.step() != Step::Ready {
                    return Err(error("Incomplete page text"));
                }
                recovery.finish(
                    &mut page.plan["model"], &page.facts, page.image.scale,
                    page.image.width as f64, page.image.height as f64,
                );
                if profiling {
                    timings.add("text_recovery", recovery_start, 1);
                }
                let phase_started = std::time::Instant::now();
                progress(Progress {
                    completed: None,
                    elapsed_seconds: None,
                    total: None,
                    stage: "assemble",
                    page_index: Some(page.index),
                    detail: None,
                })?;
                progress(
                    Progress::items("assemble", page.index - first, last - first)
                        .elapsed(timings.since(&batch_base, "assemble")),
                )?;
                let extract_original_image = r.extract_original_image && !page.layout_rotated;
                let originals = if extract_original_image {
                    tables::originals(library, data, page.index, true)?
                } else {
                    vec![]
                };
                parity_trace(
                    &format!("page-{:03}-model.json", page.index),
                    &page.plan["model"],
                )?;
                let mut q = json!({
                    "model": null,
                    "page_width": page.facts["size"][0],
                    "page_height": page.facts["size"][1],
                    "page_index": page.index,
                    "scale": page.image.scale,
                    "formula_enabled": r.formula_enabled,
                    "preserve_v4_regions": !page.rule_layout && r.layout_model_type == "pp_doclayoutv4",
                });
                // Last use of both trees. Keep just the dimensions for empty pages.
                transfer_page_data(&mut q, page.plan, page.native_text.then_some(page.facts));
                let output = crate::legacy_page::assets::assemble_rendered(
                    &q,
                    &page.image.png,
                    page.rendered_pixels.as_ref(),
                    &originals,
                    extract_original_image,
                    r.extract_original_image_iou_thresh,
                    "images/",
                    &fills,
                )?;
                for asset in output.assets {
                    let name = format!("images/{}", asset.name);
                    if let Some(&i) = asset_indices.get(&name) {
                        if assets[i].png != asset.png {
                            return Err(error("Conflicting document asset"));
                        }
                    } else {
                        asset_indices.insert(name.clone(), assets.len());
                        assets.push(crate::legacy_page::assets::Asset {
                            name,
                            png: asset.png,
                        });
                    }
                }
                for crop in output.ocr_images {
                    if post_images.insert(crop.name, Arc::new(crop.png)).is_some() {
                        return Err(error("Duplicate post-OCR crop"));
                    }
                }
                assembled.push(crate::legacy_page::page_or_empty(output.page, &q));
                ocr_pages.push(!page.native_text);
                timings.add("assemble", phase_started, 1);
                progress(
                    Progress::items("assemble", page.index - first + 1, last - first)
                        .elapsed(timings.since(&batch_base, "assemble")),
                )?;
            }
            progress(Progress {
                completed: None,
                elapsed_seconds: None,
                total: None,
                stage: "finalize",
                page_index: None,
                detail: None,
            })?;
            let phase_started = std::time::Instant::now();
            let finalized = self.finalize(Value::Array(assembled), &ocr_pages, post_images, resolve)?;
            let Value::Array(batch) = finalized else {
                return Err(error("Expected pipeline array"));
            };
            timings.add("finalize", phase_started, batch.len());
            all_pages.extend(batch);
        }
        let mut pages = crate::document_output::merge_range(all_pages, range.clone(), r.window)?;
        for (index, (size, restore_spec)) in layout_rotations {
            orientation::restore_page_with(&mut pages[index - range.start], size, &restore_spec);
        }
        let initialized = self.models.initialization_time() - initialization_base
            + timings.duration("model_initialization");
        if !initialized.is_zero() {
            timings.0.insert("model_initialization", (initialized, 1));
        }
        if profiling {
            timings.add("pipeline_total", pipeline_start, range.len());
        }
        for row in timings.rows() {
            progress(Progress {
                completed: None,
                elapsed_seconds: None,
                total: None,
                stage: "summary",
                page_index: None,
                detail: Some(format!(
                    "{}: {} items in {:.3}s",
                    row["stage"].as_str().unwrap(),
                    row["items"].as_u64().unwrap(),
                    row["seconds"].as_f64().unwrap()
                )),
            })?;
        }
        let mut metadata = json!({"source_page_count":count,"page_range":[range.start,range.end],"pages":null,"native_table_routes":null,"native_layout_routes":null,"timings":timings.rows()});
        metadata["pages"] = pages;
        metadata["native_table_routes"] = Value::Array(native_routes);
        metadata["native_layout_routes"] = Value::Array(layout_routes);
        if r.auto_classify && mappings.is_some() {
            metadata["page_text_routes"] = Value::Array(text_routes);
        }
        Ok(Output { metadata, assets })
    }
    #[allow(clippy::too_many_arguments)]
    fn layout(
        &mut self,
        image: &rapiddoc_pdf::render::RenderedPage,
        pixels: &[u8],
        facts: &Value,
        blocks: Option<&Value>,
        native_text: bool,
        r: &Request,
        resolve: &mut Resolver<'_>,
        correction: &mut Option<(rapiddoc_pdf::render::RenderedPage, orientation::PageRestore, u8)>,
    ) -> Result<(Value, Option<Value>), Error> {
        let mut ignored = r.markdown_ignore_labels.clone();
        if ignored.is_none() && r.docvortex_mode != "off" {
            ignored = Some(
                [
                    "number",
                    "header",
                    "header_image",
                    "footer",
                    "footer_image",
                    "aside_text",
                ]
                .iter()
                .map(|s| (*s).into())
                .collect(),
            );
        }
        let mut model_layout = |engine: &mut Self, filter| -> Result<Value, Error> {
            let regions = engine.models.with_lazy("layout_model", resolve, |m| {
                if r.layout_model_type == "pp_doclayoutv4" {
                    let can_orient = r.uses_layout_orientation()
                        && !native_text
                        && r.use_det_mode != "txt"
                        && facts["chars"].as_array().is_some_and(Vec::is_empty);
                    let (regions, rect) = m.layout_v4_rgb_with_rectification(
                        pixels,
                        image.width as usize,
                        image.height as usize,
                        r.threshold,
                        &r.layout_shape,
                        r.geos_library.as_deref(),
                        can_orient,
                    )?;
                    if can_orient {
                        match rect {
                            rapiddoc_inference::LayoutV4Rectification::Homography {
                                rgb,
                                width: rw,
                                height: rh,
                                matrix,
                                scale_ratio,
                                rot90_k,
                            } => {
                                let rect_scale = image.scale * scale_ratio;
                                let rect_page =
                                    orientation::encode_rectified_page(&rgb, rw, rh, rect_scale)?;
                                *correction = Some((
                                    rect_page,
                                    orientation::PageRestore::Homography {
                                        matrix,
                                        orig_scale: image.scale,
                                        rect_scale,
                                    },
                                    rot90_k,
                                ));
                                return Ok(regions);
                            }
                            rapiddoc_inference::LayoutV4Rectification::QuarterTurns(turns)
                                if turns != 0 =>
                            {
                                let (upright, pixels) =
                                    orientation::rotate_quarters(image, pixels, turns)?;
                                let (corrected, _) = m.layout_v4_rgb_with_orientation(
                                    pixels.as_raw(),
                                    upright.width as usize,
                                    upright.height as usize,
                                    r.threshold,
                                    &r.layout_shape,
                                    r.geos_library.as_deref(),
                                )?;
                                if !corrected.is_empty() {
                                    *correction = Some((
                                        upright,
                                        orientation::PageRestore::QuarterTurns(turns),
                                        turns,
                                    ));
                                    return Ok(corrected);
                                }
                            }
                            _ => {}
                        }
                    }
                    Ok(regions)
                } else if r.layout_shape == "rect" && r.layout_model_type == "pp_doclayoutv3" {
                    m.layout_rgb(
                        pixels,
                        image.width as usize,
                        image.height as usize,
                        r.threshold,
                    )?
                    .iter()
                    .map(value)
                    .collect()
                } else {
                    m.layout_polygons_rgb(
                        pixels,
                        image.width as usize,
                        image.height as usize,
                        r.threshold,
                        &r.layout_shape,
                        r.geos_library.as_deref(),
                    )
                }
            })?;
            let regions = regions
                .into_iter()
                .enumerate()
                .map(|(i, mut v)| {
                    if r.layout_model_type != "pp_doclayout_plus_l" {
                        v["order"] = json!(i);
                    }
                    v
                })
                .collect::<Vec<_>>();
            op(
                "convert_layout",
                json!({"regions":regions,"layout_shape_mode":"rect","markdown_ignore_labels":ignored,"formula_enabled":r.formula_enabled,"formula_level":0,"use_custom_ocr":false,"filter_overlaps":filter,"geos_library":r.geos_library,
                    "preserve_edge_display_formula":r.layout_model_type == "pp_doclayoutv4",
                    "preserve_v4_regions":r.layout_model_type == "pp_doclayoutv4"}),
            )
        };
        if r.docvortex_mode == "off" || blocks.is_none() && !r.native_only {
            return Ok((model_layout(self, true)?, None));
        }
        let scan = json!([{"type":"text","bbox":[0.,0.,1.,1.],"content":""}]);
        let blocks = if !native_text && array(&facts["blocks"])?.is_empty() {
            &scan
        } else {
            blocks.unwrap_or(&Value::Null)
        };
        let nonempty = blocks.as_array().is_some_and(|a| !a.is_empty());
        let mut layout = if nonempty {
            op(
                "convert_native_pdf_layout",
                json!({"blocks":blocks,"width":image.width,"height":image.height,"ignored_labels":ignored.clone().unwrap_or_default()}),
            )?
        } else {
            json!([])
        };
        if !native_text {
            for d in layout.as_array_mut().unwrap() {
                d.as_object_mut().unwrap().remove("html");
                d.as_object_mut().unwrap().remove("native_text");
            }
        }
        let reason = if r.native_only {
            Value::Null
        } else if !nonempty {
            json!("empty layout")
        } else {
            op(
                "native_pdf_layout_fallback",
                json!({"blocks":blocks,"layout":layout,"width":image.width,"height":image.height,"native_char_count":facts["chars"].as_array().map(Vec::len).unwrap_or(0)}),
            )?
        };
        if !reason.is_null() {
            return Ok((
                model_layout(self, false)?,
                Some(json!({"method":"model","reason":reason})),
            ));
        }
        if !r.native_only && native_text && r.docvortex_min_text_coverage > 0. {
            if let Some(probe) = coverage::Probe::new(
                facts, &layout, image.width as f64, image.height as f64, r.docvortex_min_text_coverage,
            ) {
                let candidate = model_layout(self, false)?;
                if probe.improves(&candidate["layout_dets"]) {
                    return Ok((candidate, Some(json!({"method":"model","reason":"improved text coverage"}))));
                }
            }
        }
        if !r.formula_enabled {
            layout
                .as_array_mut()
                .unwrap()
                .retain(|d| d["category_id"] != 13)
        }
        let mut route = json!({"method":"native","reason":if nonempty{"accepted"}else{"native_unavailable"}});
        if r.docvortex_layout_diagnostics && native_text && nonempty {
            let findings = crate::legacy_model::native_adapter::embedded_formula_diagnostics(blocks);
            if !findings.is_empty() {
                route["layout_diagnostics"] = json!(findings);
            }
        }
        Ok((json!({"layout_dets":layout}), Some(route)))
    }
}
