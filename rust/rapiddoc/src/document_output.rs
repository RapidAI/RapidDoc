//! Shared finalization of ordered, assembled pages. No inference or filesystem access.
use rapiddoc_core::Error;
use serde_json::{json, Value};
use std::path::Path;

pub fn merge(mut pages: Vec<Value>, multiple_batches: bool) -> Result<Value, Error> {
    for (index, page) in pages.iter_mut().enumerate() {
        if !page.is_object() {
            return Err(crate::legacy_page::invalid());
        }
        page["page_idx"] = json!(index);
    }
    let mut pages = Value::Array(pages);
    if multiple_batches {
        pages = crate::legacy_paragraphs::split(&pages)?;
    }
    crate::legacy_table_merge::merge(&pages)
}

pub fn render(
    pages_out: &mut Value,
    make_mode: &str,
    image_path_prefix: &str,
    magika_runtime: Option<&Path>,
) -> Result<(Value, Value), Error> {
    let mut pages = pages_out.take();
    if image_path_prefix != "images" {
        rewrite_image_prefix(&mut pages, image_path_prefix);
    }
    // Move the tree into one request and reuse it for both exporters. No
    // page clone, JSON text, or round trip through the host is necessary.
    let mut request = json!({
        "make_mode": make_mode,
        "image_path_prefix": image_path_prefix, "magika_runtime": magika_runtime,
    });
    request["pages"] = pages;
    let rendered = (|| {
        let markdown = crate::legacy_page::render(&request)?;
        request["make_mode"] = json!("content_list");
        let content = crate::legacy_page::render(&request)?;
        Ok::<_, Error>((markdown, content))
    })();
    *pages_out = request["pages"].take();
    let (markdown, content) = rendered?;
    Ok((markdown, content))
}

fn rewrite_image_prefix(value: &mut Value, prefix: &str) {
    match value {
        Value::Object(fields) => {
            for (key, child) in fields {
                if key == "html" && child.is_string() {
                    let html = child.as_str().unwrap();
                    *child =
                        Value::String(html.replace("src=\"images/", &format!("src=\"{prefix}/")));
                } else {
                    rewrite_image_prefix(child, prefix);
                }
            }
        }
        Value::Array(items) => {
            for child in items {
                rewrite_image_prefix(child, prefix);
            }
        }
        _ => {}
    }
}
