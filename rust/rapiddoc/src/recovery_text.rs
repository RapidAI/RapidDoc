use unicode_normalization::UnicodeNormalization;

pub(crate) fn key(text: &str) -> String {
    text.nfkc()
        .filter(|c| !c.is_whitespace())
        .flat_map(char::to_lowercase)
        .collect()
}

pub(crate) fn table_rows(html: &str) -> Vec<String> {
    let rows = crate::cached_regex!(r"(?is)<tr\b[^>]*>(.*?)</tr\s*>");
    let tags = crate::cached_regex!(r"(?s)<[^>]*>");
    rows.captures_iter(html)
        .map(|r| {
            key(&crate::processing::inline_output::unescape_html(
                &tags.replace_all(&r[1], ""),
            ))
        })
        .collect()
}
