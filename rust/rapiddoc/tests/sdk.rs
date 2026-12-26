use rapiddoc::{ParseOptions, RapidDoc, RapidDocConfig, RuntimeResources};
use serde_json::json;

#[test]
fn runtime_roots_support_extracted_ort_packages() {
    use rapiddoc::sdk::Resource;
    let root = std::env::temp_dir().join(format!("rapiddoc-ort-test-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let name = if cfg!(windows) {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.1.32.0.dylib"
    } else {
        "libonnxruntime.so.1.32.0"
    };
    let mut resources = RuntimeResources {
        bundle_dirs: vec![root.clone()],
        ort_library: None,
        ..Default::default()
    };
    for dir in ["lib", "onnxruntime/capi", "runtime/onnxruntime/capi"] {
        let path = root.join(dir).join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"fixture").unwrap();
        assert_eq!(resources.locate(Resource::Ort).unwrap(), path);
        resources.ort_library = Some(root.join("missing"));
        assert!(resources.locate(Resource::Ort).is_err());
        resources.ort_library = None;
        std::fs::remove_file(path).unwrap();
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn one_engine_parses_office_on_independent_threads_without_runtime_resources() {
    let engine = RapidDoc::new(
        RapidDocConfig::default(),
        RuntimeResources {
            bundle_dirs: vec![],
            allow_download: false,
            ..Default::default()
        },
    );
    let inputs: [&[u8]; 6] = [
        include_bytes!("../../../tests/migration/inputs/synthetic.doc"),
        include_bytes!("../../../tests/migration/inputs/synthetic.docx"),
        include_bytes!("../../../tests/migration/inputs/synthetic.xls"),
        include_bytes!("../../../tests/migration/inputs/synthetic.xlsx"),
        include_bytes!("../../../tests/migration/inputs/synthetic.ppt"),
        include_bytes!("../../../tests/migration/inputs/synthetic.pptx"),
    ];
    let expected: Vec<_> = inputs
        .iter()
        .map(|data| {
            serde_json::to_value(
                engine
                    .parse_bytes(data, &ParseOptions::default(), &mut |_| Ok(()))
                    .unwrap(),
            )
            .unwrap()
        })
        .collect();
    for count in [2, 4] {
        let barrier = std::sync::Barrier::new(count);
        std::thread::scope(|scope| {
            for _ in 0..count {
                let (engine, inputs, expected, barrier) = (&engine, &inputs, &expected, &barrier);
                scope.spawn(move || {
                    barrier.wait();
                    for (data, expected) in inputs.iter().zip(expected) {
                        let doc = engine
                            .parse_bytes(data, &ParseOptions::default(), &mut |_| Ok(()))
                            .unwrap();
                        assert_eq!(&serde_json::to_value(doc).unwrap(), expected);
                    }
                });
            }
        });
    }
    assert!(engine.loaded_model_roles().is_empty());
}

#[test]
fn explicit_default_table_word_boxes_do_not_change_model_plan_or_request() {
    let mut config = RapidDocConfig::default();
    let default_plan = config.model_plan().unwrap();
    let default_request = config
        .request(&ParseOptions::default(), &default_plan)
        .unwrap();
    for value in [json!(false), serde_json::Value::Null] {
        config.table_config["use_word_box"] = value;
        let plan = config.model_plan().unwrap();
        assert_eq!(
            serde_json::to_value(&plan).unwrap(),
            serde_json::to_value(&default_plan).unwrap()
        );
        assert_eq!(
            format!(
                "{:?}",
                config.request(&ParseOptions::default(), &plan).unwrap()
            ),
            format!("{default_request:?}")
        );
    }
    config.table_config["use_word_box"] = json!("false");
    assert_eq!(
        config.model_plan().unwrap_err().code,
        rapiddoc_core::ErrorCode::InvalidInput
    );
    config.table_config["use_word_box"] = json!(true);
    assert_eq!(
        config.model_plan().unwrap_err().code,
        rapiddoc_core::ErrorCode::Unsupported
    );
}

#[test]
fn office_formats_use_the_same_public_entry_without_pdf_or_model_runtimes() {
    let inputs: [(&str, &[u8]); 6] = [
        (
            "doc",
            include_bytes!("../../../tests/migration/inputs/synthetic.doc"),
        ),
        (
            "docx",
            include_bytes!("../../../tests/migration/inputs/synthetic.docx"),
        ),
        (
            "xls",
            include_bytes!("../../../tests/migration/inputs/synthetic.xls"),
        ),
        (
            "xlsx",
            include_bytes!("../../../tests/migration/inputs/synthetic.xlsx"),
        ),
        (
            "ppt",
            include_bytes!("../../../tests/migration/inputs/synthetic.ppt"),
        ),
        (
            "pptx",
            include_bytes!("../../../tests/migration/inputs/synthetic.pptx"),
        ),
    ];
    let resources = RuntimeResources {
        bundle_dirs: vec![],
        allow_download: false,
        ..Default::default()
    };
    let engine = RapidDoc::new(RapidDocConfig::default(), resources);
    for (name, data) in inputs {
        let doc = engine
            .parse_bytes(data, &ParseOptions::default(), &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert!(doc.source_page_count > 0, "{name}");
        assert!(!doc.markdown.as_str().unwrap().is_empty(), "{name}");
        assert_eq!(doc.middle_json.page_count(), doc.source_page_count);
        assert!(engine.loaded_model_roles().is_empty());
    }
}

#[test]
fn engine_defaults_and_overrides_are_isolated_by_model_family() {
    let mut config = RapidDocConfig::default();
    let defaults = config.model_plan().unwrap();
    for role in ["layout_model", "formula_model", "detector", "recognizer"] {
        // Zero lets ORT choose the thread count (Python's -1).
        assert_eq!(defaults.models[role].threads, 0, "{role}");
    }
    // Native orientation has always used the table resource settings.
    for role in ["table_model", "wired_model", "classifier", "orientation"] {
        assert_eq!(defaults.models[role].threads, 4, "{role}");
    }
    // Only V3 has the uint8 mask rewrite. V4 must keep its original graph.
    assert!(!defaults.models["layout_model"].optimize);
    config = config.layout_model("pp_doclayoutv3").table_model("slanet_plus");
    assert!(config.model_plan().unwrap().models["layout_model"].optimize);
    assert!(defaults.models["table_model"].partition_table);

    config.layout_config["engine_cfg"] = json!({"mask_uint8": false});
    config.table_config["engine_cfg"] =
        json!({"intra_op_num_threads": 2, "slanet_partition": false});
    config.ocr_config["engine_cfg"] = json!({"intra_op_num_threads": 3});
    config.ocr_config["EngineConfig.onnxruntime.intra_op_num_threads"] = json!(5);
    let plan = config.model_plan().unwrap();
    assert!(!plan.models["layout_model"].optimize);
    assert!(!plan.models["table_model"].partition_table);
    assert_eq!(plan.models["table_model"].threads, 2);
    assert_eq!(plan.models["recognizer"].threads, 5);
    assert_eq!(plan.models["detector"].threads, 5);
    assert_eq!(plan.models["formula_model"], defaults.models["formula_model"]);
}

#[test]
fn table_warmup_does_not_load_unrelated_models() {
    let mut config = RapidDocConfig {
        formula_enable: false,
        ..Default::default()
    }
    .table_model("table_transformer");
    config.ocr_config["seal_enable"] = json!(false);
    let plan = config.model_plan().unwrap();
    let request = config.request(&ParseOptions::default(), &plan).unwrap();
    let roles = plan.warmup_roles(&request);
    assert!(roles.contains(&"table_model"));
    for role in [
        "classifier",
        "wired_model",
        "formula_model",
        "seal_detector",
    ] {
        assert!(!roles.contains(&role), "{role}");
    }
    config.table_config["fallback_model_type"] = json!("unet_slanet_plus");
    let plan = config.model_plan().unwrap();
    let request = config.request(&ParseOptions::default(), &plan).unwrap();
    let roles = plan.warmup_roles(&request);
    for role in [
        "classifier",
        "wired_model",
        "fallback_table_model",
    ] {
        assert!(roles.contains(&role), "{role}");
    }
}

#[test]
fn lynxtsr_loads_both_artifacts_in_primary_and_fallback_modes() {
    use std::path::Path;

    let mut config = RapidDocConfig::default();
    config.table_config["model_dir_or_path"] = json!("weights");
    let plan = config.model_plan().unwrap();
    let request = config.request(&ParseOptions::default(), &plan).unwrap();
    assert_eq!(plan.models["table_model"].model_id, "lynxtsr_splitter");
    assert_eq!(plan.models["table_model_head"].model_id, "lynxtsr_head");
    assert_eq!(plan.models["table_model_head"].path.as_deref(), Some(Path::new("weights").join("lynxtsr_head.onnx").as_path()));
    assert!(plan.warmup_roles(&request).contains(&"table_model_head"));

    config.table_config = json!({"model_type":"table_transformer", "fallback_model_type":"lynxtsr",
                                 "fallback_model_dir_or_path":"backup"});
    let plan = config.model_plan().unwrap();
    let request = config.request(&ParseOptions::default(), &plan).unwrap();
    assert_eq!(plan.models["fallback_table_model"].model_id, "lynxtsr_splitter");
    assert_eq!(plan.models["fallback_table_model_head"].model_id, "lynxtsr_head");
    assert_eq!(plan.models["fallback_table_model"].path.as_deref(), Some(Path::new("backup").join("lynxtsr_eyes_splitter.onnx").as_path()));
    assert!(plan.warmup_roles(&request).contains(&"fallback_table_model_head"));
    assert!(!plan.warmup_roles(&request).contains(&"table_model_head"));
}

#[test]
#[ignore = "Requires a local FP32 model directory and PDF runtimes"]
fn lynxtsr_pdf_smoke() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut config = RapidDocConfig {
        formula_enable: false, parse_method: "ocr".into(), device: "cpu".into(), doc_orientation_classify: false,
        ..Default::default()
    }.layout_model("pp_doclayoutv3");
    config.ocr_config["seal_enable"] = json!(false);
    config.table_config["use_rule_table"] = json!(false);
    config.table_config["engine_cfg"] = json!({"intra_op_num_threads":4});
    config.table_config["model_dir_or_path"] = json!(root.join("build/lynxtsr-compare/weights"));
    let engine = RapidDoc::new(config, RuntimeResources { allow_download: false, ..Default::default() });
    let pdf = root.join("demo/pdfs/49－长表格-密集型.pdf");
    let result = engine.parse(pdf, &ParseOptions { end_page: Some(1), ..Default::default() }).unwrap();
    assert!(result.markdown.as_str().unwrap().contains("<table"));
    let roles = engine.loaded_model_roles();
    assert!(roles.iter().any(|role| role == "table_model"));
    assert!(roles.iter().any(|role| role == "table_model_head"));
}

#[test]
fn public_defaults_and_selection_aliases_match_python() {
    let mut config = RapidDocConfig::default()
        .layout_model("pp_doclayoutv2")
        .formula_model("pp_formulanet_plus_l")
        .table_model("unet");
    config.table_config["model_dir_or_path"] = json!("custom.onnx");
    let plan = config.model_plan().unwrap();
    assert_eq!(plan.models["layout_model"].model_id, "pp_doclayoutv2");
    assert_eq!(
        plan.models["formula_model"].model_id,
        "pp_formulanet_plus_l"
    );
    assert_eq!(
        plan.models["table_model"].path.as_deref(),
        Some(std::path::Path::new("custom.onnx"))
    );
    let request = config.request(&ParseOptions::default(), &plan).unwrap();
    assert_eq!(request.window, 64);
    assert!(request.auto_classify);
    assert!(request.clamp_page_range);
    assert_eq!(request.table_variant, "unet");
    assert_eq!(request.dpi, 200.);
    config.table_config["fallback_text_loss_threshold"] = json!(-0.1);
    assert!(config.model_plan().is_err());
}

#[test]
fn model_validation_and_resolution_are_lazy_for_office() {
    let config = RapidDocConfig::default().layout_model("invalid-model");
    let engine = RapidDoc::new(config, RuntimeResources::default());
    assert!(engine
        .parse_bytes(
            include_bytes!("../../../tests/migration/inputs/synthetic.docx"),
            &ParseOptions::default(),
            &mut |_| Ok(())
        )
        .is_ok());
    assert!(engine.warmup(&ParseOptions::default()).is_err());
    assert!(engine.loaded_model_roles().is_empty());
}

#[test]
fn explicit_null_cpu_settings_override_global_defaults() {
    let mut config = RapidDocConfig {
        cpu_spinning: Some(true),
        cpu_dynamic_block_base: Some(8),
        ..Default::default()
    };
    config.layout_config =
        json!({"engine_cfg":{"cpu_spinning":null,"cpu_dynamic_block_base":null}});
    let plan = config.model_plan().unwrap();
    assert_eq!(plan.models["layout_model"].cpu_spinning, None);
    assert_eq!(plan.models["layout_model"].cpu_dynamic_block_base, None);
    assert_eq!(plan.models["detector"].cpu_spinning, Some(true));
    config.layout_config = json!({"model_type":null});
    assert!(config.model_plan().is_err());
}
#[cfg(feature = "download-runtime")]
#[test]
fn downloaded_runtime_loads_real_cpu_sessions() {
    use rapiddoc::sdk::Resource;
    use rapiddoc_inference::registry::{cached, Descriptor};
    use sha2::{Digest, Sha256};
    let resources = rapiddoc::RuntimeResources::default();
    let runtime = resources.locate(Resource::Ort).unwrap();
    assert!(runtime.is_file());
    // A checked-in small ONNX graph keeps this deployment test independent
    // of a developer's model cache or optional model downloads.
    let model = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/table_partition/encoder.onnx");
    let sha = format!("{:x}", Sha256::digest(std::fs::read(&model).unwrap()));
    let descriptor: Descriptor = serde_json::from_value(json!({
        "runtime":runtime,"model":model,"sha256":sha,"threads":1
    }))
    .unwrap();
    let session = cached(&descriptor).unwrap();
    assert!(std::sync::Arc::ptr_eq(
        &session,
        &cached(&descriptor).unwrap()
    ));
    assert_eq!(
        session
            .lock()
            .unwrap()
            .run_table(vec![1, 1], vec![2.])
            .unwrap()["encoded"]
            .values,
        vec![4.]
    );
}

#[test]
fn device_selection_is_shared_across_model_roles() {
    for (requested, expected) in [
        ("auto", "auto"), ("dml:0", "dml"), ("directml", "dml"),
        ("webgpu", "webgpu"), ("cuda:0", "cuda"), ("cpu", "cpu"),
    ] {
        let config = RapidDocConfig { device: requested.into(), ..Default::default() };
        let plan = config.model_plan().unwrap();
        for model in plan.models.values() {
            let device = if (model.role == "formula" && expected == "dml")
                || (model.role == "formula_pdf" && matches!(expected, "dml" | "webgpu"))
            {
                "cpu"
            } else {
                expected
            };
            assert_eq!(model.device, device, "{}", model.role);
        }
    }
    let mut config = RapidDocConfig { device: "bad-device".into(), ..Default::default() };
    assert!(config.model_plan().is_err());
    config.device = "auto".into();
    config.ocr_config = json!({"EngineConfig.onnxruntime.use_cuda": false});
    config.table_config = json!({"engine_cfg":{"use_dml":true}});
    let plan = config.model_plan().unwrap();
    assert_eq!(plan.models["recognizer"].device, "cpu");
    assert_eq!(plan.models["table_model"].device, "dml");
    assert_eq!(plan.models["layout_model"].device, "auto");
    config.table_config = json!({"engine_cfg":{"use_dml":true, "use_cuda":true}});
    assert!(config.model_plan().is_err());
}

#[test]
fn ordered_document_batch_and_failure_recovery() {
    let engine = RapidDoc::new(
        RapidDocConfig { max_workers: 2, ..Default::default() },
        RuntimeResources::default(),
    );
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/migration/inputs");
    let paths = ["synthetic.docx", "synthetic.pptx", "synthetic.xlsx", "synthetic.docx"]
        .map(|name| dir.join(name));
    let options = ParseOptions::default();
    assert!(engine.parse_batch(&paths[..0], &options).unwrap().is_empty());
    let bad = [paths[0].clone(), dir.join("missing.docx")];
    assert!(engine.parse_batch(&bad, &options).err().unwrap().message.contains("missing.docx"));
    let docs = engine.parse_batch(&paths, &options).unwrap();
    assert_eq!(docs.len(), paths.len());
    for (doc, path) in docs.iter().zip(paths) {
        let serial = engine.parse(path, &options).unwrap();
        assert_eq!(serde_json::to_value(doc).unwrap(), serde_json::to_value(serial).unwrap());
    }
}

#[test]
fn stage_scheduling_and_dml_are_model_specific() {
    let mut cfg = RapidDocConfig { device: "dml".into(), ..Default::default() };
    let opts = ParseOptions::default();
    let plan = cfg.model_plan().unwrap();
    assert_eq!(plan.models["formula_model"].device, "cpu");
    assert_eq!(plan.models["detector"].device, "dml");
    assert!(!cfg.request(&opts, &plan).unwrap().pipeline_parallel);
    cfg.pipeline_parallel = Some(true);
    assert!(cfg.request(&opts, &plan).unwrap().pipeline_parallel);
    cfg = cfg.formula_model("pp_formulanet_plus_m");
    assert_eq!(cfg.model_plan().unwrap().models["formula_model"].device, "dml");
    cfg.device = "cuda".into();
    cfg.pipeline_parallel = None;
    let plan = cfg.model_plan().unwrap();
    assert!(cfg.request(&opts, &plan).unwrap().pipeline_parallel);
    cfg.pipeline_parallel = Some(false);
    assert!(!cfg.request(&opts, &plan).unwrap().pipeline_parallel);
    cfg.max_workers = 0;
    assert!(cfg.model_plan().is_err());
}

#[test]
fn rapid_formula_pdf_fastpath_and_pure_mode_plan() {
    use std::path::Path;

    let opts = ParseOptions::default();

    // 1. Default hybrid mode: both formula_model and formula_pdf_model enabled.
    let cfg = RapidDocConfig::default();
    let plan = cfg.model_plan().unwrap();
    let req = cfg.request(&opts, &plan).unwrap();
    assert!(req.formula_pdf_fastpath);
    assert!(!req.formula_pdf_only);
    assert_eq!(plan.models["formula_pdf_model"].model_id, "rapid_formula_pdf");
    assert_eq!(plan.models["formula_model"].model_id, "formula");
    let roles = plan.warmup_roles(&req);
    assert!(roles.contains(&"formula_model"));
    assert!(roles.contains(&"formula_pdf_model"));

    // 2. Pure visual mode (pdf_fastpath = false): skips formula_pdf_model.
    let mut vis = RapidDocConfig::default().formula_model("pp_formulanet_plus_m");
    vis.formula_config["pdf_fastpath"] = json!(false);
    let plan = vis.model_plan().unwrap();
    let req = vis.request(&opts, &plan).unwrap();
    assert!(!req.formula_pdf_fastpath);
    assert!(!req.formula_pdf_only);
    let roles = plan.warmup_roles(&req);
    assert!(roles.contains(&"formula_model"));
    assert!(!roles.contains(&"formula_pdf_model"));

    // 3. Pure RapidFormula-PDF lightweight mode: skips visual formula_model.
    let mut pure = RapidDocConfig { device: "dml".into(), ..Default::default() }
        .formula_model("rapid_formula_pdf");
    pure.formula_config["model_dir_or_path"] = json!("custom/rapid_formula_pdf.onnx");
    let plan = pure.model_plan().unwrap();
    let req = pure.request(&opts, &plan).unwrap();
    assert!(req.formula_pdf_fastpath);
    assert!(req.formula_pdf_only);
    assert_eq!(plan.models["formula_pdf_model"].device, "cpu");
    assert_eq!(
        plan.models["formula_pdf_model"].path.as_deref(),
        Some(Path::new("custom/rapid_formula_pdf.onnx"))
    );
    let roles = plan.warmup_roles(&req);
    assert!(roles.contains(&"formula_pdf_model"));
    assert!(!roles.contains(&"formula_model"));

    // 4. Custom pdf_model_dir_or_path override in hybrid mode.
    let mut custom = RapidDocConfig::default();
    custom.formula_config["pdf_model_dir_or_path"] = json!("alt/pdf.onnx");
    let plan = custom.model_plan().unwrap();
    assert_eq!(
        plan.models["formula_pdf_model"].path.as_deref(),
        Some(Path::new("alt/pdf.onnx"))
    );
    assert!(plan.models["formula_model"].path.is_none());
}

#[test]
#[ignore = "Requires local rapid_formula_pdf.onnx, PDFium, and ORT runtimes"]
fn rapid_formula_pdf_real_pdfs_parity() {
    use rapiddoc_core::Limits;
    use rapiddoc_inference::formula::pdf_formula::{
        PdfFormulaNode, DEFAULT_MAX_NODES, DEFAULT_MIN_CONF, DEFAULT_PAD_PT,
    };
    use rapiddoc_inference::model_store::Catalog;
    use rapiddoc_inference::{Device, Model};
    use rapiddoc_pdf::formula_primitives::extract_page_regions;
    use std::path::PathBuf;

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pdfium = PathBuf::from(
        std::env::var("RAPIDDOC_PDFIUM_LIBRARY").expect("RAPIDDOC_PDFIUM_LIBRARY"),
    );
    let ort = PathBuf::from(
        std::env::var("RAPIDDOC_ORT_LIBRARY").expect("RAPIDDOC_ORT_LIBRARY"),
    );
    let model_path = PathBuf::from(
        std::env::var("RAPID_FORMULA_PDF_MODEL").expect("RAPID_FORMULA_PDF_MODEL"),
    );
    let catalog = Catalog::bundled().unwrap();
    let (_, entry) = catalog.model("rapid_formula_pdf").unwrap();
    let mut model = Model::load(
        &ort,
        &model_path,
        &entry.sha256,
        Device::Cpu,
        4,
        isize::MAX as usize / 4,
    )
    .unwrap();

    // 1. Dual-layer OCR / scan gate on demo/pdfs/05.pdf (page 0)
    let scan_bytes = std::fs::read(root.join("demo/pdfs/05.pdf")).unwrap();
    let scan_res = extract_page_regions(
        &pdfium,
        &scan_bytes,
        0,
        &[[0.0, 0.0, 400.0, 400.0]],
        true,
        DEFAULT_PAD_PT,
        24,
        None,
        &Limits::default(),
    )
    .unwrap();
    println!("05.pdf gate: born_digital={} reason={}", scan_res.born_digital, scan_res.gate_reason);
    assert!(!scan_res.born_digital);

    // 2. Real formula regions across 示例1-论文模板.pdf (p5 MathType), demo1.pdf (p2), and demo2.pdf (p1)
    let cases: &[(&str, usize, &[[f64; 4]])] = &[
        (
            "demo/pdfs/示例1-论文模板.pdf",
            5,
            &[
                // MathType eq (2.1): sum_{i=1}^{+\infty} 1/n^2 = pi^2/6
                [255.0, 392.0, 345.0, 445.0],
                // MathType eq (2.2): 1/sqrt(2pi) \int_R e^{-x^2/2} = 1
                [245.0, 470.0, 360.0, 525.0],
            ],
        ),
        (
            "demo/pdfs/demo1.pdf",
            2,
            &[
                // Q_% = a + b(\Delta P) + Y / (1 + exp((T - T_half) / S))
                [270.0, 405.0, 460.0, 455.0],
            ],
        ),
        (
            "demo/pdfs/demo2.pdf",
            1,
            &[
                // IEEE paper eq (1)
                [360.0, 385.0, 560.0, 420.0],
            ],
        ),
        ("demo/pdfs/demo1.pdf", 3, &[[282.96, 279.36, 398.88, 310.32]]),
        ("demo/pdfs/demo1.pdf", 2, &[[434.16, 497.52, 453.24, 510.12]]),
        ("demo/pdfs/demo2.pdf", 2, &[[340.2, 134.28, 533.52, 162.36]]),
    ];

    for &(rel_path, page_idx, bboxes) in cases {
        let bytes = std::fs::read(root.join(rel_path)).unwrap();
        let extracted = extract_page_regions(
            &pdfium,
            &bytes,
            page_idx,
            bboxes,
            false,
            DEFAULT_PAD_PT,
            24,
            None,
            &Limits::default(),
        )
        .unwrap();
        assert!(extracted.born_digital, "{rel_path} p{page_idx} must be born-digital");
        for (i, region) in extracted.regions.iter().enumerate() {
            assert!(
                region.skip_reason.is_none(),
                "{rel_path} p{page_idx} r{i} skipped: {:?}",
                region.skip_reason
            );
            let nodes: Vec<PdfFormulaNode> = region
                .nodes
                .iter()
                .map(|nd| PdfFormulaNode {
                    ch: nd.ch.clone(),
                    font: nd.font.clone(),
                    size: nd.size,
                    flags: nd.flags,
                    bbox: nd.bbox,
                    is_rule: nd.is_rule,
                })
                .collect();
            let pred = model
                .recognize_pdf_formula(&nodes, &region.bmps, region.bmp_size, DEFAULT_MIN_CONF, DEFAULT_MAX_NODES)
                .unwrap();
            println!(
                "RUST_PARITY|{}|p{}|r{}|nodes={}|ok={}|min={:.4}|latex={}",
                rel_path, page_idx, i, nodes.len(), pred.ok, pred.min_conf, pred.latex
            );
            let rejection = match (rel_path, page_idx) {
                ("demo/pdfs/demo1.pdf", 2) if bboxes[0][0] > 400.0 => Some("glyph_conflict"),
                ("demo/pdfs/demo2.pdf", 2) => Some("operator_script"),
                _ => None,
            };
            if let Some(reason) = rejection {
                assert!(!pred.ok && pred.latex.is_empty());
                assert_eq!(pred.reason, reason);
            } else {
                assert!(pred.ok, "{rel_path} p{page_idx} r{i} failed: {:?}", pred);
                if rel_path == "demo/pdfs/demo1.pdf" && page_idx == 3 {
                    assert!(pred.latex.contains("i - 1"));
                }
            }
        }
    }
}
