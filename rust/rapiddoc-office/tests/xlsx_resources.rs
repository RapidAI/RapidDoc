#[path = "../../test_support/current_python.rs"]
mod current_python;
use rapiddoc_office::xlsx;
use serde_json::{json, Value};
use std::io::Read;
#[path = "support/image_parity.rs"]
mod image_parity;
use image_parity::normalize;
#[test]
fn original_xlsx_full_resources_and_order() {
    let mut raw = vec![];
    flate2::read::GzDecoder::new(
        &include_bytes!("../../../tests/fixtures/office_rust_reference_068/xlsx_resources.json.gz")
            [..],
    )
    .read_to_end(&mut raw)
    .unwrap();
    let fixture: Value = serde_json::from_slice(&raw).unwrap();
    let fixture = current_python::current("xlsx_resources", fixture);
    for c in fixture["cases"].as_array().unwrap() {
        let bytes: std::sync::Arc<[u8]> = c["package_hex"]
            .as_str()
            .unwrap()
            .as_bytes()
            .chunks_exact(2)
            .map(|s| u8::from_str_radix(std::str::from_utf8(s).unwrap(), 16).unwrap())
            .collect::<Vec<_>>()
            .into();
        for q in c["queries"].as_array().unwrap() {
            let actual = xlsx::Workbook::open(bytes.clone()).and_then(|w| {
                w.into_pages(
                    q["include_hidden"].as_bool().unwrap(),
                    q["gap"].as_u64().map(|v| v as u32),
                    q["singleton"].as_bool().unwrap(),
                )
            });
            if q.get("error").is_some() {
                assert!(
                    actual.is_err(),
                    "{} expected error {}",
                    c["name"],
                    q["error"]
                );
                continue;
            }
            let mut actual = json!(actual.unwrap_or_else(|e| panic!("{}: {e}", c["name"])));
            normalize(&mut actual);
            if actual != q["pages"] {
                let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../build/xlsx-resource-diff.json");
                std::fs::write(
                    path,
                    serde_json::to_vec_pretty(&json!({"name":c["name"],"query":q,"actual":actual}))
                        .unwrap(),
                )
                .unwrap();
                panic!(
                    "{} resources differ; build/xlsx-resource-diff.json",
                    c["name"]
                );
            }
        }
    }
}
#[test]
fn cached_rich_images_and_sparse_merges_match_workbook_projection() {
    let data = &include_bytes!("../../../tests/fixtures/xlsx_rich_images.xlsx")[..];
    let pages = rapiddoc_office::xlsx::convert(data.into(), false, None, true)
        .unwrap()
        .pages;
    let workbook = rapiddoc_office::xlsx::Workbook::open(data.into()).unwrap();
    assert_eq!(pages, workbook.into_pages(false, None, true).unwrap());
    let html = pages[0][0]["content"].as_str().unwrap();
    assert_eq!(html.matches("<img ").count(), 2);
    assert!(html.find("Web caption").unwrap() < html.find("Local caption").unwrap());
    assert_eq!(html.matches("#VALUE!").count(), 2);
    assert!(!html.contains("Unavailable"));
    assert!(html.contains("colspan=\"2\""));
}

#[test]
fn cross_sheet_chart_and_comments() {
    let data = &include_bytes!("../../../tests/fixtures/xlsx_comments_charts.xlsx")[..];
    let pages = rapiddoc_office::xlsx::convert(data.into(), false, None, true)
        .unwrap()
        .pages;
    assert_eq!(pages.len(), 3);
    let source = serde_json::to_string(&pages[0]).unwrap();
    let summary = serde_json::to_string(&pages[1]).unwrap();
    let graph = serde_json::to_string(&pages[2]).unwrap();
    assert!(
        source.contains("Reviewed value") && source.contains("Reviewer") && source.contains("A2")
    );
    assert!(
        summary.contains("Annual totals") && summary.contains("Ducks") && summary.contains("38")
    );
    assert!(graph.contains("Trend") && graph.contains("Ducks"));
    assert!(!summary.contains("Secret") && !summary.contains("Private chart"));
}
