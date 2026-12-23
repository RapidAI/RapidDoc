use regex::Regex;
use std::{collections::HashMap, sync::LazyLock};

pub fn repetitive(latex: &str) -> bool {
    static TOKEN: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\\[A-Za-z]+|[A-Za-z0-9]+").unwrap());
    let tokens: Vec<_> = TOKEN.find_iter(latex).map(|token| token.as_str()).collect();
    if tokens.len() < 128 {
        return false;
    }
    let mut counts = HashMap::new();
    for token in &tokens {
        let count = counts.entry(*token).or_insert(0usize);
        *count += 1;
        if *count * 3 >= tokens.len() {
            return true;
        }
    }

    // Match Python's non-overlapping count for each decoder fragment.
    const WIDTH: usize = 8;
    let mut repeats = HashMap::new();
    for (start, fragment) in tokens.windows(WIDTH).enumerate() {
        let (end, count) = repeats.entry(fragment).or_insert((0, 0));
        if start >= *end {
            *end = start + WIDTH;
            *count += 1;
            if *count * WIDTH * 3 >= tokens.len() {
                return true;
            }
        }
    }
    false
}

