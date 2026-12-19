//! cargo run --release -p rapiddoc --example parse_batch -- a.pdf b.docx
use rapiddoc::{ParseOptions, RapidDoc, RapidDocConfig, RuntimeResources};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let paths: Vec<_> = std::env::args_os()
        .skip(1)
        .map(std::path::PathBuf::from)
        .collect();
    if paths.is_empty() {
        return Err("Usage: parse_batch INPUT...".into());
    }
    let config = RapidDocConfig {
        max_workers: 2,
        pipeline_parallel: None,
        ..Default::default()
    };
    let engine = RapidDoc::new(config, RuntimeResources::default());
    let docs = engine.parse_batch(&paths, &ParseOptions::default())?;
    for (path, doc) in paths.iter().zip(docs) {
        println!(
            "{}: {} pages, {} images",
            path.display(),
            doc.middle_json.page_count(),
            doc.images.len()
        );
    }
    Ok(())
}
