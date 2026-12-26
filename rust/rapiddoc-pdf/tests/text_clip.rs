use rapiddoc_core::Limits;
use rapiddoc_pdf::legacy_chars;
use std::path::Path;

#[test]
fn clipping_keeps_partial_glyph_and_ocr_on_rotated_pages() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let library = std::env::var_os("PDFIUM_LIBRARY_PATH")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(test_pdfium::library);
    let bytes = std::fs::read(root.join("tests/fixtures/text-clip.pdf")).unwrap();
    for index in 0..2 {
        let page =
            legacy_chars::read(&library, &bytes, index, None, true, &Limits::pdf_host()).unwrap();
        let value = serde_json::to_value(page).unwrap();
        let chars = value["chars"].as_array().unwrap();
        let text: String = chars.iter().map(|c| c["char"].as_str().unwrap()).collect();
        assert_eq!(
            text.split_whitespace().collect::<Vec<_>>(),
            ["KEEP", "A", "BODY", "OCR", "ONLY"]
        );
        assert!(
            chars.iter().find(|c| c["char"] == "A").unwrap()["char_idx"]
                .as_u64()
                .unwrap()
                > 10
        );
    }
}

#[path = "../../test_support/pdfium.rs"]
mod test_pdfium;
