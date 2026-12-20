use rapiddoc_office::convert::parse_document;
use std::sync::Arc;

fn main() {
    let jpeg = include_bytes!("../../../../demo/images/table_14_90.jpg");
    let image = turbojpeg::decompress(jpeg, turbojpeg::PixelFormat::RGB).unwrap();
    assert_eq!((image.width, image.height), (606, 864));
    assert!(image.pixels.iter().any(|&p| p != image.pixels[0]));
    println!("TurboJPEG OK 606x864");
    use freetype_sys as ft;
    let font = include_bytes!("../../../../rust/rapiddoc-office/src/metafile/aileron-default.ttf");
    // The static font bytes outlive the face. Release the face before its library.
    unsafe {
        let mut library = std::ptr::null_mut();
        let mut face = std::ptr::null_mut();
        assert_eq!(ft::FT_Init_FreeType(&mut library), 0);
        assert_eq!(
            ft::FT_New_Memory_Face(library, font.as_ptr(), font.len() as _, 0, &mut face),
            0
        );
        assert_eq!(ft::FT_Set_Pixel_Sizes(face, 0, 24), 0);
        assert_ne!(ft::FT_Get_Char_Index(face, 65), 0);
        assert_eq!(ft::FT_Load_Char(face, 65, ft::FT_LOAD_RENDER), 0);
        assert!((*(*face).glyph).bitmap.rows > 0);
        assert_eq!(ft::FT_Done_Face(face), 0);
        assert_eq!(ft::FT_Done_FreeType(library), 0);
    }
    println!("FreeType OK");
    for (name, data) in [
        (
            "docx",
            include_bytes!("../../../../demo/docx/equations.docx").as_slice(),
        ),
        (
            "xlsx",
            include_bytes!("../../../../demo/xlsx/xlsx_05_table_with_title.xlsx").as_slice(),
        ),
        (
            "pptx",
            include_bytes!("../../../../demo/pptx/powerpoint_sample.pptx").as_slice(),
        ),
    ] {
        let doc = parse_document(
            Arc::from(data),
            "mm_markdown",
            "images",
            &Default::default(),
            false,
            None,
        )
        .unwrap();
        let md = doc.markdown.as_str().unwrap();
        assert!(!md.trim().is_empty() && doc.source_page_count > 0);
        println!(
            "{name} pages={} bytes={} {:?}",
            doc.source_page_count,
            md.len(),
            md.chars().take(40).collect::<String>()
        );
    }
    println!("OFFICE OK");
}
