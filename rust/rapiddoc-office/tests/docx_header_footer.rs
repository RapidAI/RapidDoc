use rapiddoc_office::docx::{body, Source};
use std::io::{Cursor, Write};

fn convert(contents: &str) -> body::Body {
    let xml = format!(
        r#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><w:body>{contents}</w:body></w:document>"#
    );
    let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    for (name, value) in [
        (
            "[Content_Types].xml",
            r#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Override PartName="/main.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>"#,
        ),
        (
            "_rels/.rels",
            r#"<Relationships><Relationship Id="main" Type="a/officeDocument" Target="main.xml"/></Relationships>"#,
        ),
        (
            "_rels/main.xml.rels",
            r#"<Relationships><Relationship Id="h" Type="a/header" Target="head.xml"/><Relationship Id="f" Type="a/footer" Target="foot.xml"/><Relationship Id="blank" Type="a/header" Target="empty.xml"/></Relationships>"#,
        ),
        ("main.xml", xml.as_str()),
        (
            "head.xml",
            r#"<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:r><w:t>Title</w:t></w:r></w:p></w:hdr>"#,
        ),
        (
            "foot.xml",
            r#"<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:r><w:t>Note</w:t></w:r></w:p></w:ftr>"#,
        ),
        (
            "empty.xml",
            r#"<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p/></w:hdr>"#,
        ),
    ] {
        zip.start_file(name, zip::write::SimpleFileOptions::default())
            .unwrap();
        zip.write_all(value.as_bytes()).unwrap();
    }
    body::convert(Source::open(zip.finish().unwrap().into_inner().into()).unwrap()).unwrap()
}

#[test]
fn layout_only_break_does_not_shift_headers() {
    let doc = convert(
        r#"<w:p><w:pPr><w:sectPr><w:headerReference w:type="default" r:id="h"/><w:pgMar w:top="0"/></w:sectPr></w:pPr></w:p>
        <w:p><w:pPr><w:sectPr/></w:pPr></w:p>
        <w:sectPr><w:headerReference w:type="default" r:id="blank"/></w:sectPr>"#,
    );
    assert_eq!(doc.pages.iter().map(Vec::len).collect::<Vec<_>>(), [1, 0]);
    assert!(doc.diagnostics.is_empty());
}

#[test]
fn long_inherited_sections() {
    for shared in [false, true] {
        let refs = if shared {
            r#"<w:headerReference w:type="default" r:id="h"/><w:footerReference w:type="default" r:id="f"/>"#
        } else {
            ""
        };
        let breaks = "<w:p><w:pPr><w:sectPr/></w:pPr></w:p>".repeat(4958);
        let doc = convert(&format!(
            "<w:p><w:pPr><w:sectPr>{refs}</w:sectPr></w:pPr></w:p>{breaks}<w:sectPr/>"
        ));
        assert_eq!(doc.pages.len(), 4960);
        for page in doc.pages {
            if shared {
                assert_eq!(page.len(), 2);
                assert!(matches!(page[0].kind, body::Kind::Header));
                assert!(matches!(page[1].kind, body::Kind::Footer));
            } else {
                assert!(page.is_empty());
            }
        }
    }
}

#[test]
fn hidden_first_page_variant_and_explicit_reset() {
    let doc = convert(
        r#"<w:p><w:pPr><w:sectPr><w:headerReference w:type="first" r:id="h"/><w:footerReference w:type="default" r:id="f"/></w:sectPr></w:pPr></w:p>
    <w:p><w:pPr><w:sectPr><w:titlePg/></w:sectPr></w:pPr></w:p>
    <w:sectPr><w:titlePg/><w:headerReference w:type="first" r:id="blank"/></w:sectPr>"#,
    );
    assert_eq!(
        doc.pages.iter().map(Vec::len).collect::<Vec<_>>(),
        [1, 2, 1]
    );
    assert!(matches!(doc.pages[2][0].kind, body::Kind::Footer));
}

#[test]
fn wrapped_section_provides_inheritance_only() {
    let doc = convert(
        r#"<w:sdt><w:sdtContent><w:p><w:pPr><w:sectPr><w:headerReference w:type="default" r:id="h"/><w:pgMar w:header="0" w:footer="0" w:top="0" w:bottom="0" w:left="0" w:right="0"/></w:sectPr></w:pPr></w:p></w:sdtContent></w:sdt><w:sectPr/>"#,
    );
    assert_eq!(doc.pages.len(), 1);
    assert!(matches!(doc.pages[0][0].kind, body::Kind::Header));
}
