use regex::Regex;
use std::{
    collections::{HashMap, HashSet},
    sync::LazyLock,
};

/// 长周期检测最多需要四次拷贝和一个检查间隔，Python 与 Rust 共用回看长度。
pub const REPEAT_HISTORY: usize = 1024;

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

fn environment_counts(row: &[i64]) -> (usize, usize) {
    let mut begins = 0usize;
    let mut ends = 0usize;
    for w in row.windows(3) {
        if w[0] == 82 && w[2] == 113 {
            if w[1] == 2601 {
                begins += 1;
            } else if w[1] == 492 {
                ends += 1;
            }
        }
    }
    (begins, ends)
}

fn has_replayed_block(row: &[i64], tail: &[i64]) -> bool {
    let n = row.len();
    if n != 768 && n != REPEAT_HISTORY {
        return false;
    }
    let stop = if n == 768 { 129 } else { n - 256 };
    for offset in 33..stop {
        let start = n - offset - 256;
        if row[start] != tail[0] || &row[start..n - offset] != tail {
            continue;
        }
        if row[offset..] == row[..n - offset] {
            return false;
        }
        const WIDTH: usize = 12;
        let phrase_count = n - WIDTH + 1;
        let split = phrase_count - 512;
        let earlier: HashSet<&[i64]> = (0..split).map(|i| &row[i..i + WIDTH]).collect();
        let mut added: HashSet<&[i64]> = HashSet::new();
        for i in split..phrase_count {
            let p = &row[i..i + WIDTH];
            if !earlier.contains(p) {
                added.insert(p);
            }
        }
        if added.is_empty() {
            return true;
        }
        if n == REPEAT_HISTORY && offset < 256 && added.len() < WIDTH {
            let tail_split = phrase_count - 256;
            let before_tail: HashSet<&[i64]> = (0..tail_split).map(|i| &row[i..i + WIDTH]).collect();
            return (tail_split..phrase_count).all(|i| before_tail.contains(&row[i..i + WIDTH]));
        }
        return false;
    }
    false
}

/// 检查尾窗是否为连续 128 次 `\quad`（[82, 2189] 或 [2189, 82]）。
pub fn is_quad_spacing_loop(tail: &[i64]) -> bool {
    if tail.len() != 256 {
        return false;
    }
    let (a, b) = (tail[0], tail[1]);
    if !matches!((a, b), (82, 2189) | (2189, 82)) {
        return false;
    }
    tail.iter()
        .enumerate()
        .skip(2)
        .all(|(i, &v)| v == if i % 2 == 0 { a } else { b })
}

/// 检查 PP-FormulaNet 原词元序列，识别长周期、交替项复读与未闭合环境累积。
pub fn has_repeating_tail(row: &[i64]) -> bool {
    let n = row.len();
    if n < 768 {
        return false;
    }
    let tail = &row[n - 256..];
    let previous: HashSet<i64> = row[n - 768..n - 256].iter().copied().collect();
    let current: HashSet<i64> = tail.iter().copied().collect();
    if !current.is_subset(&previous) {
        return false;
    }
    // 28 是 &，51 是等号。
    if row[n - 128..].contains(&28) {
        let (begins, ends) = environment_counts(tail);
        return tail.iter().filter(|&&v| v == 51).count() >= 2
            && begins.min(ends) >= 2
            && has_replayed_block(row, tail);
    }
    if row.iter().filter(|&&v| v == 2601).count() >= 16 {
        let (begins, ends) = environment_counts(row);
        if begins >= ends + 16 {
            return true;
        }
    }
    if current.len() * 2 <= previous.len() {
        let mut counts: HashMap<&[i64], usize> = HashMap::new();
        for w in tail.windows(8) {
            *counts.entry(w).or_default() += 1;
        }
        if counts.len() <= 128 && counts.values().copied().max().unwrap_or(0) >= 16 {
            return true;
        }
    }
    for period in 33..192 {
        if row[n - 1] != row[n - 1 - period] {
            continue;
        }
        let span = 512.max(4 * period);
        if n < span + 256 {
            continue;
        }
        let recent = &row[n - span..];
        if recent[period..] != recent[..span - period] {
            continue;
        }
        let history = &row[n - (span + 256)..];
        if history[period..] != history[..history.len() - period] {
            return true;
        }
    }
    !row[n - 512..].contains(&28) && has_replayed_block(row, tail)
}

/// 解码期循环早停检查，融合原有短周期守卫与 MinerU 4.5 检查点复读检测。
pub fn should_stop_early(table: &[i64], hist: &[usize], prev_len: usize, it: usize) -> bool {
    let len = hist.len();
    let rep = |span: usize, k: usize| {
        len >= span + k && hist[len - span..] == hist[len - span - k..len - k]
    };
    if hist[len - 1] == 2
        || len >= 2561
        || (1..=16).any(|k| rep(96, k))
        || (len >= 242 && it % 6 == 0 && (17..=128).any(|k| rep(224, k)))
    {
        return true;
    }
    let pos = len.saturating_sub(1);
    let prev_pos = prev_len.saturating_sub(1);
    if pos >= 512 && (pos / 256) > (prev_pos / 256) {
        let checkpoint = (pos / 256) * 256;
        let start = (checkpoint + 1).saturating_sub(REPEAT_HISTORY).max(1);
        let window: Vec<i64> = hist[start..=checkpoint]
            .iter()
            .filter_map(|&id| table.get(id).copied())
            .collect();
        if window.len() >= 256 {
            let recent = &window[window.len() - 256..];
            if checkpoint % 512 == 0 {
                if (1..=32).any(|p| recent[p..] == recent[..256 - p]) {
                    return true;
                }
            } else if is_quad_spacing_loop(recent) {
                return true;
            }
            if checkpoint >= 768 && has_repeating_tail(&window) {
                return true;
            }
        }
    }
    false
}
