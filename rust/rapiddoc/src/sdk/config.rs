//! One configuration/default/alias policy for all supported host languages.
use super::*;
#[test]
fn disabled_modes_are_independent_and_validated() {
    use pipeline::DisabledMode;
    let mut config = Config {
        table_enable: false,
        formula_enable: false,
        ..Config::default()
    };
    let opts = ParseOptions::default();
    let request = config.request(&opts, &config.model_plan().unwrap()).unwrap();
    assert_eq!(request.formula_disabled_mode, DisabledMode::Text);
    assert_eq!(request.table_disabled_mode, DisabledMode::Text);
    config.table_config = json!({"disabled_mode":"image"});
    config.formula_config = json!({"disabled_mode":"both"});
    let request = config.request(&opts, &config.model_plan().unwrap()).unwrap();
    assert_eq!(request.table_disabled_mode, DisabledMode::Image);
    assert_eq!(request.formula_disabled_mode, DisabledMode::Both);
    config.formula_config = json!({"disabled_mode":"invalid"});
    assert!(config.model_plan().is_err());
}

#[test]
fn cuda_batch_width_request() {
    let mut config = Config::default();
    let mut plan = config.model_plan().unwrap();
    let opts = ParseOptions::default();
    for device in ["cpu", "webgpu", "cuda"] {
        plan.models.get_mut("formula_model").unwrap().device = device.into();
        let expected = if device == "cuda" {
            rapiddoc_inference::formula::rapidformula::cuda_batch_width().unwrap()
        } else {
            1
        };
        assert_eq!(config.request(&opts, &plan).unwrap().formula_batch_size, expected);
    }
    for n in [32, 1, 16, 4] {
        config.formula_config = json!({"batch_num": n});
        assert_eq!(config.request(&opts, &plan).unwrap().formula_batch_size, n);
    }
}

fn object() -> Value {
    json!({})
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// Maximum simultaneous documents in parse_batch. AUTO_WORKERS uses host limits.
    pub max_workers: usize,
    /// None enables stage overlap on CUDA only.
    pub pipeline_parallel: Option<bool>,
    pub layout_config: Value,
    pub ocr_config: Value,
    pub formula_config: Value,
    pub table_config: Value,
    pub image_config: Value,
    pub parse_method: String,
    pub formula_enable: bool,
    pub table_enable: bool,
    pub lang: String,
    pub make_md_mode: String,
    pub pdf_pages_batch: usize,
    pub cpu_spinning: Option<bool>,
    pub cpu_dynamic_block_base: Option<usize>,
    pub device: String,
    pub doc_orientation_classify: bool,
    pub crop_sampling: rapiddoc_inference::crop::Sampling,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            max_workers: super::AUTO_WORKERS,
            pipeline_parallel: None,
            layout_config: object(),
            ocr_config: object(),
            formula_config: object(),
            table_config: object(),
            image_config: object(),
            parse_method: "auto".into(),
            formula_enable: true,
            table_enable: true,
            lang: "ch".into(),
            make_md_mode: "mm_markdown".into(),
            pdf_pages_batch: crate::pdf_source::DEFAULT_BATCH,
            cpu_spinning: None,
            cpu_dynamic_block_base: None,
            device: ["RAPID_DOC_DEVICE_MODE", "MINERU_DEVICE_MODE"]
                .into_iter()
                .filter_map(|key| std::env::var(key).ok())
                .map(|value| value.trim().to_owned())
                .find(|value| !value.is_empty())
                .unwrap_or_else(|| "cpu".into()),
            doc_orientation_classify: std::env::var("USE_DOC_ORIENTATION_CLASSIFY").is_ok_and(
                |v| {
                    matches!(
                        v.trim().to_lowercase().as_str(),
                        "true" | "1" | "yes" | "on"
                    )
                },
            ),
            crop_sampling: Default::default(),
        }
    }
}
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ParseOptions {
    pub start_page: usize,
    /// Exclusive upper bound. Python converts its inclusive end_page_id once.
    pub end_page: Option<usize>,
    pub parse_method: Option<String>,
    pub formula_enable: Option<bool>,
    pub table_enable: Option<bool>,
    pub lang: Option<String>,
    pub image_dir_name: Option<String>,
    pub doc_orientation_classify: Option<bool>,
    pub draw_layout: bool,
    pub draw_span: bool,
    pub draw_line_sort: bool,
    pub dump_orig_pdf: bool,
    pub empty_format: Option<String>,
    pub latex_delimiters: Option<rapiddoc_office::document_output::inline::Delimiters>,
}
impl Config {
    pub fn layout_model(mut self, name: impl Into<String>) -> Self {
        self.layout_config["model_type"] = Value::String(name.into());
        self
    }
    pub fn formula_model(mut self, name: impl Into<String>) -> Self {
        self.formula_config["model_type"] = Value::String(name.into());
        self
    }
    pub fn table_model(mut self, name: impl Into<String>) -> Self {
        self.table_config["model_type"] = Value::String(name.into());
        self
    }
    pub fn model_plan(&self) -> Result<ModelPlan, Error> {
        ModelPlan::new(self)
    }
    pub fn request(
        &self,
        options: &ParseOptions,
        plan: &ModelPlan,
    ) -> Result<pipeline::Request, Error> {
        if self.pdf_pages_batch == 0 {
            return Err(invalid("pdf_pages_batch must be positive"));
        }
        let (l, o, f, t, i) = (
            &self.layout_config,
            &self.ocr_config,
            &self.formula_config,
            &self.table_config,
            &self.image_config,
        );
        let method = options
            .parse_method
            .as_deref()
            .unwrap_or(&self.parse_method);
        if !matches!(method, "auto" | "txt" | "ocr") {
            return Err(invalid("parse_method must be auto/txt/ocr"));
        }
        let layout = l["model_type"].as_str().unwrap_or("pp_doclayoutv4");
        let native_only = layout == "docvortex_rule";
        let mode = l["docvortex_mode"]
            .as_str()
            .unwrap_or(if native_only { "rule" } else { "off" });
        if !matches!(mode, "off" | "rule" | "rule_plus_s") || native_only && mode == "off" {
            return Err(invalid("Invalid docvortex_mode"));
        }
        if mode == "rule_plus_s" {
            return Err(Error {
                code: ErrorCode::Unsupported,
                message: "rule_plus_s is deferred".into(),
            });
        }
        let formula_enabled = options.formula_enable.unwrap_or(self.formula_enable);
        let formula_model_type = f["model_type"].as_str().unwrap_or("rapid_formula_m");
        let formula_pdf_only = formula_model_type == "rapid_formula_pdf";
        let formula_pdf_fastpath = formula_pdf_only
            || f.get("pdf_fastpath").and_then(Value::as_bool).unwrap_or(true);
        let formula_batch = if let Some(n) = f.get("batch_num") {
            n.clone()
        } else if formula_enabled
            && !formula_pdf_only
            && plan.models.get("formula_model").is_some_and(|m| {
                matches!(m.model_id.as_str(), "formula" | "rapid_formula_m")
                    && (m.device == "cuda" || (cfg!(feature = "cuda") && m.device == "auto"))
            })
        {
            json!(rapiddoc_inference::formula::rapidformula::cuda_batch_width()?)
        } else {
            json!(1)
        };
        let page_rectification = l
            .get("page_rectification")
            .and_then(Value::as_bool)
            .unwrap_or_else(|| {
                std::env::var("RAPIDDOC_PAGE_RECTIFICATION")
                    .ok()
                    .filter(|v| !v.trim().is_empty())
                    .map(|v| matches!(v.trim().to_lowercase().as_str(), "true" | "1" | "yes" | "on"))
                    .unwrap_or(true)
            });
        let mut request = json!({
            "start_page":options.start_page,"end_page":options.end_page,"window":self.pdf_pages_batch,
            "doc_orientation_classify":options.doc_orientation_classify.unwrap_or(self.doc_orientation_classify),
            "page_rectification":page_rectification,"docvortex_mode":mode,"native_only":native_only,
            "docvortex_min_text_coverage":l["docvortex_min_text_coverage"].as_f64().unwrap_or(0.),
            "docvortex_layout_diagnostics":l["docvortex_layout_diagnostics"].as_bool().unwrap_or(false),
            "native_text":method!="ocr","auto_classify":method=="auto","clamp_page_range":true,
            "pipeline_parallel":self.pipeline_parallel.unwrap_or_else(||plan.models.get("detector").is_some_and(|m|m.device=="cuda")),
            "formula_enabled":formula_enabled,"formula_batch_size":formula_batch,
            "formula_disabled_mode":f.get("disabled_mode").unwrap_or(&json!("text")),
            "table_disabled_mode":t.get("disabled_mode").unwrap_or(&json!("text")),
            "table_formula_enabled":t.get("table_formula_enable").unwrap_or(&json!(true)),
            "table_enabled":options.table_enable.unwrap_or(self.table_enable),"seal_enabled":o.get("seal_enable").unwrap_or(&json!(true)),
            "lang":options.lang.as_deref().unwrap_or(&self.lang),"table_variant":plan.table_variant,
            "layout_shape":plan.layout_shape,"layout_model_type":layout,
            "rule_table_engine":t.get("rule_table_engine").unwrap_or(&json!("docvortex")),
            "use_rule_table":t.get("use_rule_table").and_then(Value::as_bool).unwrap_or(true)&&!t["force_ocr"].as_bool().unwrap_or(false),
            "use_compare_table":t.get("use_compare_table").and_then(Value::as_bool).unwrap_or(false),
            "cls_conf_threshold":t.get("cls_conf_threshold").unwrap_or(&json!(0.9)),
            "rule_table_score_threshold":t.get("rule_table_score_threshold").unwrap_or(&json!(crate::processing::table_native_rule::DEFAULT_THRESHOLD)),
            "fallback_table_variant":plan.fallback_table_variant,
            "fallback_text_loss_threshold":t.get("fallback_text_loss_threshold").unwrap_or(&json!(0.2)),
            "fallback_to_text":t.get("fallback_to_text").unwrap_or(&json!(false)),
            "threshold":l.get("conf_thresh").filter(|v|v.as_f64().is_some_and(|n|n!=0.)).unwrap_or(&json!(0.3)),
            "markdown_ignore_labels":l.get("markdown_ignore_labels"),"use_det_mode":o.get("use_det_mode").unwrap_or(&json!("auto")),
            "table_force_ocr":t.get("force_ocr").and_then(Value::as_bool).unwrap_or(false),
            "lynxtsr_ocr_refine":t.get("lynxtsr_ocr_refine").and_then(Value::as_bool).unwrap_or(true),
            "extract_original_image":i.get("extract_original_image").unwrap_or(&json!(false)),
            "image_ocr":i.get("ocr_enable").unwrap_or(&json!(false)),
            "extract_original_image_iou_thresh":i.get("extract_original_image_iou_thresh").unwrap_or(&json!(0.9)),
            "crop_sampling":o.get("crop_sampling").cloned().unwrap_or(serde_json::to_value(self.crop_sampling).unwrap()),
        });
        // A single serde boundary validates numeric and boolean fields for every
        // host. No host-specific default table or model alias implementation.
        request["dpi"] = json!(crate::pdf_source::DEFAULT_DPI);
        request["formula_pdf_fastpath"] = json!(formula_pdf_fastpath);
        request["formula_pdf_only"] = json!(formula_pdf_only);
        serde_json::from_value(request).map_err(|e| invalid(e.to_string()))
    }
}
