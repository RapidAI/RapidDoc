//! Shared finalization of ordered, assembled pages. No inference or filesystem access.
use rapiddoc_core::Error;
use serde_json::{json, Value};
use std::path::Path;

/// Validate source indices before rebasing. A missing tail or a duplicate
/// must not turn into a plausible document with consecutive page numbers.
#[cfg(not(target_os = "emscripten"))]
pub(crate) fn merge_range(
    pages: Vec<Value>,
    range: std::ops::Range<usize>,
    batch_size: usize,
) -> Result<Value, Error> {
    if batch_size == 0 || pages.len() != range.len() {
        return Err(crate::legacy_page::invalid());
    }
    merge_pages(pages, range.len() > batch_size, Some(range.start))
}

#[cfg(not(target_os = "emscripten"))]
pub fn merge(pages: Vec<Value>, multiple_batches: bool) -> Result<Value, Error> {
    merge_pages(pages, multiple_batches, None)
}

#[cfg(not(target_os = "emscripten"))]
fn merge_pages(
    mut pages: Vec<Value>,
    multiple_batches: bool,
    first: Option<usize>,
) -> Result<Value, Error> {
    for (index, page) in pages.iter_mut().enumerate() {
        if !page.is_object()
            || first.is_some_and(|start| page["page_idx"].as_u64() != Some((start + index) as u64))
        {
            return Err(crate::legacy_page::invalid());
        }
        page["page_idx"] = Value::from(index);
    }
    let mut pages = Value::Array(pages);
    if multiple_batches {
        pages = crate::legacy_paragraphs::split(&pages)?;
    }
    crate::legacy_table_merge::merge_owned(pages)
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

#[cfg(all(target_arch = "wasm32", not(target_os = "emscripten")))]
pub fn finish_pdf(pages: Vec<Value>, first: usize, end: usize) -> Result<Value, Error> {
    if first >= end || pages.len() > 1000 {
        return Err(crate::legacy_page::invalid());
    }
    render_pdf(merge_range(pages, first..end, 1)?)
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn render_pdf(mut pages: Value) -> Result<Value, Error> {
    let (markdown, content) = render(&mut pages, "mm_markdown", "images", None)?;
    let mut result = json!({});
    result["middle_json"] = pages;
    result["markdown"] = markdown;
    result["content_list_json"] = content;
    Ok(result)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::legacy_page::{finish_batch, page_or_empty};

    fn blank(index: usize) -> Value {
        page_or_empty(
            Value::Null,
            &json!({
                "page_index":index, "page_width":320.5, "page_height":240.0
            }),
        )
    }

    #[test]
    fn validate_source_range_before_rebasing() {
        for pages in [
            vec![blank(5)],
            vec![blank(5), blank(5)],
            vec![blank(6), blank(5)],
            vec![blank(4), blank(5)],
            vec![blank(5), blank(7)],
        ] {
            assert!(merge_range(pages, 5..7, 1).is_err());
        }
        assert!(finish_batch(json!([blank(5)]), &[]).is_err());
    }

    #[test]
    fn blank_tail_survives_single_and_multiple_windows() {
        let batch = finish_batch(json!([blank(5), blank(6)]), &[false, true]).unwrap();
        let pages = batch.as_array().unwrap();
        let mut merged = merge_range(pages.clone(), 5..7, 1).unwrap();
        assert_eq!(merged, merge_range(pages.clone(), 5..7, 2).unwrap());
        assert_eq!(merged[0]["page_idx"], 0);
        assert_eq!(merged[1]["page_idx"], 1);
        assert_eq!(merged[1]["page_size"], json!([320, 240]));
        let (md, items) = render(&mut merged, "mm_markdown", "images", None).unwrap();
        assert!(md.as_str().unwrap().trim().is_empty());
        assert_eq!(items, json!([]));
        assert_eq!(merged.as_array().unwrap().len(), 2);
    }
}
