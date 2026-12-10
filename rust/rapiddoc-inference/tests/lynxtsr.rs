use rapiddoc_inference::{
    model_store::Catalog,
    registry::{Descriptor, Models},
    table_transformer::Token,
};
use serde::Deserialize;
use std::{collections::BTreeMap, fs, path::PathBuf};

#[derive(Deserialize)]
struct Case {
    id: String,
    image: PathBuf,
    tokens: Vec<Token>,
    grid: Vec<Vec<(usize, usize, String)>>,
}

#[test]
#[ignore = "Requires the LynxTSR weights, ONNX Runtime and exported Python crop references"]
fn python_crop_parity() {
    let root = PathBuf::from(std::env::var_os("LYNXTSR_BENCH_DIR").unwrap());
    let runtime = PathBuf::from(std::env::var_os("LYNXTSR_ORT").unwrap());
    let catalog = Catalog::bundled().unwrap();
    let mut descriptors = BTreeMap::new();
    for role in ["lynxtsr_splitter", "lynxtsr_head"] {
        let (_, model) = catalog.model(role).unwrap();
        descriptors.insert(
            role.into(),
            Descriptor {
                runtime: runtime.clone(),
                model: root.join("weights").join(&model.filename),
                sha256: model.sha256.clone(),
                device: "cpu".into(),
                threads: 4,
                max_elements: 16_000_000,
                cpu_spinning: Some(false),
                cpu_dynamic_block_base: None,
                cpu_force_spinning_stop: None,
                cpu_shared_arena: None,
                operator_libraries: vec![],
                optimization: None,
            },
        );
    }
    let mut models = Models::new(descriptors);
    let cases: Vec<Case> =
        serde_json::from_slice(&fs::read(root.join("rust-cases.json")).unwrap()).unwrap();
    assert_eq!(cases.len(), 40);
    let mut mismatches = Vec::new();
    for case in cases {
        let cells = models
            .lynxtsr_cells(
                "lynxtsr_splitter",
                "lynxtsr_head",
                &mut |_| unreachable!("models supplied"),
                &fs::read(case.image).unwrap(),
                &case.tokens,
            )
            .unwrap();
        let mut actual = vec![
            Vec::new();
            cells
                .iter()
                .map(|c| c.row_nums.last().unwrap() + 1)
                .max()
                .unwrap()
        ];
        for cell in cells {
            actual[cell.row_nums[0]].push((cell.row_nums.len(), cell.column_nums.len(), cell.text));
        }
        if actual != case.grid {
            eprintln!(
                "{}: actual {} rows, expected {}",
                case.id,
                actual.len(),
                case.grid.len()
            );
            mismatches.push(case.id);
        }
    }
    assert!(mismatches.is_empty(), "{mismatches:?}");
}

#[test]
#[ignore = "Requires the benchmark crops, PP-OCRv6 weights and ONNX Runtime"]
fn small_ocr_grid_reread_benchmark() {
    use rapiddoc_inference::{crop, lynxtsr::refine_cell_text, table_transformer::Cell};
    use serde_json::json;
    use std::time::Instant;

    let root = PathBuf::from(std::env::var_os("LYNXTSR_BENCH_DIR").unwrap());
    let ocr = PathBuf::from(std::env::var_os("LYNXTSR_OCR_MODELS").unwrap());
    let runtime = PathBuf::from(std::env::var_os("LYNXTSR_ORT").unwrap());
    let catalog = Catalog::bundled().unwrap();
    let descriptors = [
        "lynxtsr_splitter",
        "lynxtsr_head",
        "pp_ocrv6_det_small",
        "pp_ocrv6_rec_small",
    ]
    .into_iter()
    .map(|role| {
        let (_, model) = catalog.model(role).unwrap();
        let dir = if role.starts_with("lynxtsr") {
            root.join("weights")
        } else {
            ocr.clone()
        };
        (
            role.to_owned(),
            Descriptor {
                runtime: runtime.clone(),
                model: dir.join(&model.filename),
                sha256: model.sha256.clone(),
                device: "cpu".into(),
                threads: 4,
                max_elements: 64_000_000,
                cpu_spinning: Some(false),
                cpu_dynamic_block_base: None,
                cpu_force_spinning_stop: None,
                cpu_shared_arena: None,
                operator_libraries: vec![],
                optimization: None,
            },
        )
    })
    .collect();
    let mut models = Models::new(descriptors);
    let cases: Vec<Case> =
        serde_json::from_slice(&fs::read(root.join("rust-cases.json")).unwrap()).unwrap();
    let mut predictions = Vec::new();
    let mut resolve = |_: &str| unreachable!("models supplied");
    let html = |cells: &[Cell]| {
        let mut html = String::from("<table>");
        let rows = cells
            .iter()
            .map(|c| c.row_nums.last().unwrap())
            .max()
            .unwrap()
            + 1;
        for row in 0..rows {
            html.push_str("<tr>");
            for cell in cells.iter().filter(|c| c.row_nums[0] == row) {
                html.push_str(&format!(
                    "<td rowspan=\"{}\" colspan=\"{}\">",
                    cell.row_nums.len(),
                    cell.column_nums.len()
                ));
                html.push_str(
                    &cell
                        .text
                        .replace('&', "&amp;")
                        .replace('<', "&lt;")
                        .replace('>', "&gt;"),
                );
                html.push_str("</td>");
            }
            html.push_str("</tr>");
        }
        html.push_str("</table>");
        html
    };
    for case in cases {
        let png = fs::read(case.image).unwrap();
        let boxes = models
            .with_lazy("pp_ocrv6_det_small", &mut resolve, |m| {
                m.detect_table_png(&png)
            })
            .unwrap()
            .into_iter()
            .map(|d| d.points)
            .collect::<Vec<_>>();
        let crops = crop::pipeline_pixels_batch(&png, &boxes).unwrap();
        let results = models
            .with_lazy("pp_ocrv6_rec_small", &mut resolve, |m| {
                m.recognize_images(&crops, 6)
            })
            .unwrap();
        let tokens = boxes
            .iter()
            .zip(results)
            .enumerate()
            .filter(|(_, (_, r))| r.confidence >= 0.5 && !r.text.trim().is_empty())
            .map(|(i, (quad, r))| Token {
                bbox: std::array::from_fn(|j| {
                    let axis = j % 2;
                    let coords = quad.iter().map(|p| f64::from(p[axis]));
                    if j < 2 {
                        coords.fold(f64::INFINITY, f64::min)
                    } else {
                        coords.fold(f64::NEG_INFINITY, f64::max)
                    }
                }),
                text: r.text,
                block_num: 0,
                line_num: i,
                span_num: 0,
                confidence: r.confidence,
            })
            .collect::<Vec<_>>();
        let mut cells = models
            .lynxtsr_cells(
                "lynxtsr_splitter",
                "lynxtsr_head",
                &mut resolve,
                &png,
                &tokens,
            )
            .unwrap();
        let basic = html(&cells);
        let started = Instant::now();
        let mut extra_crops = 0;
        refine_cell_text(&png, &mut cells, &tokens, &[], |crops| {
            extra_crops += crops.len();
            let results = models.with_lazy("pp_ocrv6_rec_small", &mut resolve, |m| {
                m.recognize_images(crops, 6)
            })?;
            Ok(results
                .into_iter()
                .map(|r| (r.text, r.confidence))
                .collect())
        })
        .unwrap();
        predictions.push(json!({"id":case.id,"basic":basic,"refined":html(&cells),"extra_crops":extra_crops,"ms":started.elapsed().as_secs_f64()*1000.}));
    }
    fs::write(
        root.join("rust-ocr-refined.json"),
        serde_json::to_vec_pretty(&predictions).unwrap(),
    )
    .unwrap();
}
