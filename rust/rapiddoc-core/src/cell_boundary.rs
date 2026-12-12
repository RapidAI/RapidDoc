//! Visible cell text boundaries shared by OCR and cross-page table joining.
pub fn continues(previous: &str, current: &str) -> bool {
    let mut tail = previous.chars().rev();
    let (Some(left), Some(right)) = (tail.next(), current.chars().next()) else {
        return false;
    };
    if matches!(left, '-' | '‐' | '‑' | '\u{ad}') && right.is_alphanumeric() {
        return (previous == "-" && right.is_ascii_digit())
            || tail.next().is_some_and(char::is_alphanumeric);
    }
    let url = |s: &str| s.starts_with("https://") || s.starts_with("http://");
    if left == '/' && url(previous) {
        return !url(current);
    }
    if !current.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    if matches!(left, '.' | ',') && tail.next().is_some_and(|c| c.is_ascii_digit()) {
        return left == '.' || current.len() == 3;
    }
    if !left.is_ascii_digit() {
        return false;
    }
    let prefix = previous.trim_end_matches(|c: char| c.is_ascii_digit());
    prefix
        .strip_suffix('.')
        .is_some_and(|s| s.ends_with(|c: char| c.is_ascii_digit()))
        || (current.len() == 1 && prefix.ends_with(char::is_alphabetic))
}
