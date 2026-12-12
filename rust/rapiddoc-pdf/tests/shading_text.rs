#[cfg(target_os = "windows")]
#[test]
fn shading_does_not_prevent_text_extraction() {
    use lopdf::{dictionary, Document, Object, Stream};
    use rapiddoc_core::{Limits, PageRange};
    use std::path::Path;

    let library = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../.venv/Lib/site-packages/pypdfium2_raw/pdfium.dll");
    let mut pdf = Document::with_version("1.7");
    let pages = pdf.new_object_id();
    let font = pdf.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica",
    });
    let function = pdf.add_object(dictionary! {
        "FunctionType" => 2,
        "Domain" => vec![0.into(), 1.into()],
        "C0" => vec![0.into(), 0.into(), 0.into()],
        "C1" => vec![1.into(), 1.into(), 1.into()],
        "N" => 1,
    });
    let shading = pdf.add_object(dictionary! {
        "ShadingType" => 2,
        "ColorSpace" => "DeviceRGB",
        "Coords" => vec![0.into(), 0.into(), 200.into(), 200.into()],
        "Function" => function,
    });
    let contents = pdf.add_object(Stream::new(
        dictionary! {},
        b"/Gradient sh\nBT /F1 12 Tf 20 100 Td (Native text) Tj ET\n0 10 m 80 10 l S".to_vec(),
    ));
    let page = pdf.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages,
        "MediaBox" => vec![0.into(), 0.into(), 200.into(), 200.into()],
        "Contents" => contents,
        "Resources" => dictionary! {
            "Font" => dictionary! { "F1" => font },
            "Shading" => dictionary! { "Gradient" => shading },
        },
    });
    pdf.objects.insert(
        pages,
        dictionary! { "Type" => "Pages", "Count" => 1, "Kids" => vec![Object::Reference(page)] }
            .into(),
    );
    let catalog = pdf.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
    pdf.trailer.set("Root", catalog);
    let mut data = Vec::new();
    pdf.save_to(&mut data).unwrap();

    let extracted = rapiddoc_pdf::extract(
        &library,
        &data,
        None,
        &PageRange::default(),
        &Limits::default(),
    )
    .unwrap();
    assert_eq!(extracted.pages[0].text.trim(), "Native text");
    assert_eq!(extracted.pages[0].paths.len(), 1);
    assert_eq!(extracted.pages[0].object_count, 3);
}
