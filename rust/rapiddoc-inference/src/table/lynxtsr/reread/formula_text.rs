//! Text selection for formula hints in table cells only.
use regex::Regex;
use std::sync::LazyLock;

/// Math-mode spaces between decimal digits have no visual meaning. Keep
/// delimiters, operators, signs and the entire left side of assignments.
pub(super) fn join_digits(text: &str) -> Option<String> {
    static NUMBER: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^(?:[0-9 .,+()/=-]|\\(?:pm|times|cdot|%))+$").unwrap());
    let math = text.strip_prefix('$')?.strip_suffix('$')?;
    let value = math.rsplit_once('=').map_or(math, |(_, rhs)| rhs);
    if math.len() > 512 || !value.contains(' ') || !NUMBER.is_match(value) {
        return None;
    }
    // A bare sequence of integers can be separate observations. Only undo
    // token spacing when the expression supplies additional math context.
    if value == math && value.bytes().all(|b| b.is_ascii_digit() || b == b' ') {
        return None;
    }
    static SPLIT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[0-9.]+(?: +[0-9.]+)+").unwrap());
    let mut result = String::new();
    let mut last = 0;
    for group in SPLIT.find_iter(value) {
        let raw = group.as_str();
        // Multiple decimal points or intact digit groups may represent distinct values.
        if raw.matches('.').count() > 1
            || raw
                .as_bytes()
                .windows(2)
                .any(|pair| pair.iter().all(u8::is_ascii_digit))
        {
            return None;
        }
        if last == 0 {
            result.push_str(&text[..1 + math.len() - value.len()]);
        }
        result.push_str(&value[last..group.start()]);
        result.extend(raw.chars().filter(|&c| c != ' '));
        last = group.end();
    }
    if last == 0 {
        return None;
    }
    result.push_str(&value[last..]);
    result.push('$');
    Some(result)
}

/// Only roman labels with a flat, ASCII-only representation are eligible.
/// Unrecognized commands, scripts and groups fail the final allowlist.
pub(super) fn label(text: &str) -> Option<String> {
    static WORD: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\\(?:mathrm|text) *\{([A-Za-z ]+)\}").unwrap());
    static FLAT: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^[A-Za-z]{2}[A-Za-z0-9()=.%,-]{0,46}$").unwrap());
    let math = text.strip_prefix('$')?.strip_suffix('$')?;
    if math.len() > 96 || !WORD.is_match(math) {
        return None;
    }
    let label = WORD
        .replace_all(math, "$1")
        .replace(r"\left(", "(")
        .replace(r"\right)", ")")
        .replace(r"\%", "%")
        .replace(r"\ ", "")
        .replace(' ', "");
    if !FLAT.is_match(&label) {
        return None;
    }
    let mut depth = 0;
    for c in label.bytes() {
        match c {
            b'(' => depth += 1,
            b')' if depth == 0 => return None,
            b')' => depth -= 1,
            _ => {}
        }
    }
    (depth == 0).then_some(label)
}

pub(super) fn confirmed(label: &str, ocr: &str, confidence: f64) -> bool {
    if !(0.98..=1.0).contains(&confidence) || !ocr.is_ascii() || ocr.len() > 96 {
        return false;
    }
    ocr.bytes().filter(|&b| b != b' ').eq(label.bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joins_split_decimals_without_rewriting_math() {
        for (src, dst) in [
            (r"$1 2 . 5 \pm 0 . 3$", r"$12.5 \pm 0.3$"),
            (r"$V_{2}^{h} = 4 3 , 5 6 7$", r"$V_{2}^{h} = 43 , 567$"),
            (r"$- 1 . 2 \times 4$", r"$- 1.2 \times 4$"),
        ] {
            assert_eq!(join_digits(src).as_deref(), Some(dst));
            assert_eq!(join_digits(dst), None);
        }
    }

    #[test]
    fn protects_scripts_equations_and_untrusted_content() {
        for input in [
            r"$\mathrm{H}_{2}$",
            r"$\mathrm{SO}_{4}^{2-}$",
            r"$\mathrm{mg}\cdot L^{-1}$",
            r"$\frac{1 2}{3}$",
            r"$\text{1 2}$",
            r"$\text{中文}$",
            r"$\mathrm{Na}{}$",
            r"$\mathrm{Na}<img>$",
            r"$\mathrm{Na})($",
            "1 2",
            "$1 2$",
            "$x = 12 34$",
            "$1.5 2.5$",
            "$1 2 . 3 . 4$",
        ] {
            assert_eq!(label(input), None);
            assert_eq!(join_digits(input), None);
        }
    }

    #[test]
    fn requires_agreement_on_case_numbers_and_symbols() {
        let original = label(r"$\mathrm{Sample}=15\left(95\%\right)$").unwrap();
        assert!(confirmed(&original, "Sample = 15 (95 %)", 0.999));
        assert!(!confirmed(&original, "Sample = 16 (95 %)", 1.0));
        assert!(!confirmed(&original, "Sample = 15 (95)", 1.0));
        assert!(!confirmed("sampl", "sample", 0.999));
        assert_eq!(label(r"$\mathrm { C l }$").as_deref(), Some("Cl"));
        assert!(confirmed("Cl", "Cl", 0.999));
        for other in ["CI", "cl", "Cl2", "C1", "Cl<script>", "☃"] {
            assert!(!confirmed("Cl", other, 1.0));
        }
        assert!(!confirmed("Cl", "Cl", 0.95));
        assert!(!confirmed("Cl", "Cl", f64::NAN));
    }
}
