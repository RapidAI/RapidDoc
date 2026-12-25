use rapiddoc_office::doc::body as doc_body;
use rapiddoc_office::docx::{body, spans, Source};
use rapiddoc_office::ole::OleReader;
use std::io::{Cursor, Write};
use std::path::Path;
use std::sync::Arc;

fn build_docx(contents: &str, app_pages: Option<usize>) -> Arc<[u8]> {
    let xml = format!(
        r#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><w:body>{contents}</w:body></w:document>"#
    );
    let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let mut entries: Vec<(&str, String)> = vec![
        (
            "[Content_Types].xml",
            r#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Override PartName="/main.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>"#.into(),
        ),
        (
            "_rels/.rels",
            r#"<Relationships><Relationship Id="main" Type="a/officeDocument" Target="main.xml"/></Relationships>"#.into(),
        ),
        (
            "_rels/main.xml.rels",
            r#"<Relationships><Relationship Id="h1" Type="a/header" Target="h1.xml"/><Relationship Id="h2" Type="a/header" Target="h2.xml"/></Relationships>"#.into(),
        ),
        ("main.xml", xml),
        (
            "h1.xml",
            r#"<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:r><w:t>Sec1Header</w:t></w:r></w:p></w:hdr>"#.into(),
        ),
        (
            "h2.xml",
            r#"<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:r><w:t>Sec2Header</w:t></w:r></w:p></w:hdr>"#.into(),
        ),
    ];
    if let Some(p) = app_pages {
        entries.push((
            "docProps/app.xml",
            format!(
                r#"<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"><Pages>{p}</Pages><Application>WPS Office</Application></Properties>"#
            ),
        ));
    }
    for (name, value) in entries {
        zip.start_file(name, zip::write::SimpleFileOptions::default())
            .unwrap();
        zip.write_all(value.as_bytes()).unwrap();
    }
    zip.finish().unwrap().into_inner().into()
}

fn page_texts(doc: &body::Body) -> Vec<Vec<String>> {
    doc.pages
        .iter()
        .map(|page| {
            page.iter()
                .map(|b| match &b.content {
                    body::Content::Spans(s) => spans::visible(s),
                    body::Content::Text(_) => format!("{:?}", b.kind),
                    _ => String::new(),
                })
                .collect()
        })
        .collect()
}

#[test]
fn docx_tier1_lrpb_br_pbb_and_deduplication() {
    let bytes = build_docx(
        r#"
        <w:p><w:r><w:t>P1</w:t></w:r></w:p>
        <w:p><w:r><w:br w:type="page"/></w:r></w:p>
        <w:p><w:r><w:lastRenderedPageBreak/><w:t>P2</w:t></w:r></w:p>
        <w:p><w:pPr><w:pageBreakBefore w:val="0"/></w:pPr><w:r><w:t>P2Same</w:t></w:r></w:p>
        <w:p><w:pPr><w:pageBreakBefore/></w:pPr><w:r><w:t>P3</w:t></w:r></w:p>
        <w:p><w:r><w:lastRenderedPageBreak/><w:t>P4</w:t></w:r></w:p>
        <w:sectPr/>
        "#,
        None,
    );
    let doc = body::convert(Source::open(bytes).unwrap()).unwrap();
    assert_eq!(
        page_texts(&doc),
        vec![
            vec!["P1"],
            vec!["P2", "P2Same"],
            vec!["P3"],
            vec!["P4"],
        ]
    );
}

#[test]
fn docx_cross_page_table_intact_and_section_header_aligned() {
    let bytes = build_docx(
        r#"
        <w:p><w:r><w:t>Before</w:t></w:r></w:p>
        <w:tbl>
          <w:tr><w:tc><w:p><w:r><w:t>H1</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>H2</w:t></w:r></w:p></w:tc></w:tr>
          <w:tr>
            <w:tc><w:p><w:r><w:lastRenderedPageBreak/><w:t>R1C1</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:lastRenderedPageBreak/><w:t>R1C2</w:t></w:r></w:p></w:tc>
          </w:tr>
        </w:tbl>
        <w:p><w:r><w:t>AfterOnPage2</w:t></w:r></w:p>
        <w:p><w:pPr><w:sectPr><w:headerReference w:type="default" r:id="h1"/></w:sectPr></w:pPr></w:p>
        <w:p><w:r><w:t>Sec2Body</w:t></w:r></w:p>
        <w:sectPr><w:headerReference w:type="default" r:id="h2"/></w:sectPr>
        "#,
        None,
    );
    let doc = body::convert(Source::open(bytes).unwrap()).unwrap();
    assert_eq!(doc.pages.len(), 3);
    assert_eq!(
        doc.pages[0]
            .iter()
            .filter(|b| matches!(b.kind, body::Kind::Table))
            .count(),
        1
    );
    assert!(page_texts(&doc)[0].iter().any(|t| t == "Sec1Header"));
    assert_eq!(page_texts(&doc)[1], vec!["AfterOnPage2"]);
    assert!(page_texts(&doc)[2].iter().any(|t| t == "Sec2Body"));
    assert!(page_texts(&doc)[2].iter().any(|t| t == "Sec2Header"));
}

#[test]
fn docx_tier2_calibrates_wps_like_doc_using_app_pages() {
    let mut body_xml = String::new();
    for i in 1..=60 {
        body_xml.push_str(&format!(
            "<w:p><w:r><w:t>第{i}段：{}</w:t></w:r></w:p>",
            "测试流式分页估算内容。".repeat(6)
        ));
    }
    body_xml.push_str("<w:sectPr/>");
    let bytes = build_docx(&body_xml, Some(4));
    let doc = body::convert(Source::open(bytes).unwrap()).unwrap();
    assert_eq!(doc.pages.len(), 4);
    let total: usize = doc.pages.iter().map(Vec::len).sum();
    assert_eq!(total, 60);
    assert!(doc.pages.iter().all(|p| !p.is_empty()));
}

#[test]
fn real_fixtures_match_python_pagination_counts() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for (rel, expected) in [
        ("demo/docx/demo1-docx.docx", 12usize),
        ("demo/docx/section.docx", 8usize),
        ("demo/docx/test.docx", 4usize),
        ("demo/ms_office_docs/docx_01.docx", 15usize),
    ] {
        let path = root.join(rel);
        if !path.exists() {
            continue;
        }
        let bytes: Arc<[u8]> = std::fs::read(&path).unwrap().into();
        let doc = body::convert(Source::open(bytes).unwrap()).unwrap();
        assert_eq!(doc.pages.len(), expected, "DOCX mismatch for {rel}");
    }
    let doc_path = root.join("tests/fixtures/docvortex_migration/docx_01.doc");
    if doc_path.exists() {
        let bytes: Arc<[u8]> = std::fs::read(&doc_path).unwrap().into();
        let mut ole = OleReader::open(bytes).unwrap();
        let doc = doc_body::convert(&mut ole).unwrap();
        assert_eq!(doc.pages.len(), 15, "DOC mismatch for docx_01.doc");
    }
}
