//! PP-FormulaNet LaTeX post-processing and delimiter/environment repair.
//! Parity with `rapid_doc/model/formula/fix_utils.py` (synced from MinerU 4.5.2).
use crate::error;
use fancy_regex::Regex as FancyRegex;
use rapiddoc_core::{Error, ErrorCode};
use regex::Regex;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::LazyLock;

const ENV_TYPES: &[&str] = &[
    "array", "matrix", "pmatrix", "bmatrix", "vmatrix", "Bmatrix", "Vmatrix", "cases", "aligned",
    "gathered", "align", "align*",
];

const TEX_GROUP_EXCEPTIONS: &[&str] = &["\\verb", "%", "def", "command"];

const SINGLE_CHAR_DELIMITERS: &str = "()[]|/.<>⌊⌋⌈⌉⟨⟩⟮⟯⎰⎱";

const CONTROL_WORD_DELIMITERS: &[&str] = &[
    "\\langle",
    "\\rangle",
    "\\lang",
    "\\rang",
    "\\lfloor",
    "\\rfloor",
    "\\lceil",
    "\\rceil",
    "\\lvert",
    "\\rvert",
    "\\lVert",
    "\\rVert",
    "\\vert",
    "\\Vert",
    "\\backslash",
    "\\lbrace",
    "\\rbrace",
    "\\lbrack",
    "\\rbrack",
    "\\lparen",
    "\\rparen",
    "\\lt",
    "\\gt",
    "\\uparrow",
    "\\downarrow",
    "\\updownarrow",
    "\\Uparrow",
    "\\Downarrow",
    "\\Updownarrow",
    "\\uarr",
    "\\uArr",
    "\\Uarr",
    "\\darr",
    "\\dArr",
    "\\Darr",
    "\\lgroup",
    "\\rgroup",
    "\\lmoustache",
    "\\rmoustache",
];

static PP_COMMAND_REPLACEMENTS: LazyLock<HashMap<&'static str, &'static str>> = LazyLock::new(|| {
    HashMap::from([
        (r"\textell", r"\ell"),
        (r"\dag", r"\dagger"),
        (r"\ddag", r"\ddagger"),
        (r"\Tilde", r"\tilde"),
        (r"\hdots", r"\cdots"),
        (r"\pounds", "£"),
        (r"\textcent", "¢"),
        (r"\copyright", "©"),
        (r"\P", "¶"),
        (r"\l", "ł"),
        (r"\Bar", r"\bar"),
        (r"\Breve", r"\breve"),
        (r"\Dot", r"\dot"),
        (r"\Chi", "Χ"),
        (r"\textmu", "µ"),
        (r"\textoneoldstyle", "1"),
        (r"\sp", "^"),
        (r"\sb", "_"),
        (r"\precneq", "⪱"),
        (r"\succneq", "⪲"),
        (r"\textlangle", "⟨"),
        (r"\textrangle", "⟩"),
        (r"\textbar", "|"),
        (r"\textless", "<"),
        (r"\textgreater", ">"),
        (r"\llangle", r"\langle\!\langle"),
        (r"\rrangle", r"\rangle\!\rangle"),
        (r"\textellipsis", "…"),
        (r"\textquotedblleft", "“"),
        (r"\textquotedblright", "”"),
        (r"\slash", "/"),
        (r"\eqno", r"\quad"),
        (r"\relax", "{}"),
        (r"\up", " "),
        (r"\operatornamewithlimits", r"\operatorname*"),
        (r"\bigtimes", r"\mathop{\times}"),
        (r"\/", " "),
        (r"\em", ""),
        (r"\normalfont", ""),
        (r"\displaylimits", ""),
        (r"\textsc", ""),
        (r"\theequation", "{}"),
    ])
});

static UP_COMMAND_REPLACEMENTS: LazyLock<HashMap<String, String>> = LazyLock::new(|| {
    let lower_greek = [
        "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta", "theta",
        "vartheta", "iota", "kappa", "varkappa", "lambda", "mu", "nu", "xi", "omicron", "pi",
        "varpi", "rho", "varrho", "sigma", "varsigma", "tau", "upsilon", "phi", "varphi", "chi",
        "psi", "omega",
    ];
    let upper_greek = [
        "Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma", "Upsilon", "Phi", "Psi", "Omega",
    ];
    let mut m = HashMap::new();
    for name in lower_greek.iter().chain(upper_greek.iter()) {
        m.insert(format!(r"\up{name}"), format!(r"\{name}"));
    }
    for name in upper_greek {
        m.insert(format!(r"\Up{}", name.to_lowercase()), format!(r"\{name}"));
    }
    for ch in ('a'..='z').chain('A'..='Z') {
        m.insert(format!(r"\up{ch}"), format!(r"\mathrm{{{ch}}}"));
    }
    m.insert(r"\uppartial".to_owned(), r"\partial".to_owned());
    m.insert(r"\upmathfrak".to_owned(), r"\mathfrak".to_owned());
    m.insert(r"\upint".to_owned(), "⨛".to_owned());
    m.insert(r"\upmodels".to_owned(), "⫫".to_owned());
    m
});

fn check_len(s: &str) -> Result<(), Error> {
    if s.len() > rapiddoc_core::resources::limit(65_536) {
        Err(error(ErrorCode::ResourceLimit, "公式文本超过64KB"))
    } else {
        Ok(())
    }
}

fn limit_err(e: impl std::fmt::Display) -> Error {
    error(ErrorCode::ResourceLimit, e)
}

fn replace_fancy<F>(re: &FancyRegex, s: &str, mut f: F) -> Result<String, Error>
where
    F: FnMut(&fancy_regex::Captures<'_>) -> String,
{
    let mut out = String::with_capacity(s.len());
    let mut last = 0;
    for cap in re.captures_iter(s) {
        let cap = cap.map_err(limit_err)?;
        let m = cap.get(0).unwrap();
        out.push_str(&s[last..m.start()]);
        out.push_str(&f(&cap));
        last = m.end();
    }
    if last == 0 {
        return Ok(s.to_owned());
    }
    out.push_str(&s[last..]);
    check_len(&out)?;
    Ok(out)
}

fn is_latex_letter(c: char) -> bool {
    c.is_ascii_alphabetic()
}

fn is_escaped(chars: &[char], pos: usize) -> bool {
    let mut backslashes = 0usize;
    let mut j = pos;
    while j > 0 && chars[j - 1] == '\\' {
        backslashes += 1;
        j -= 1;
    }
    backslashes % 2 == 1
}

fn skip_whitespace(chars: &[char], mut pos: usize) -> usize {
    while pos < chars.len() && matches!(chars[pos], ' ' | '\t' | '\r' | '\n') {
        pos += 1;
    }
    pos
}

fn has_following_script(chars: &[char], end: usize) -> bool {
    let pos = skip_whitespace(chars, end);
    pos < chars.len() && matches!(chars[pos], '^' | '_' | '\'')
}

fn parse_delimiter_end(chars: &[char], pos: usize) -> Option<usize> {
    let start = skip_whitespace(chars, pos);
    if start >= chars.len() {
        return None;
    }
    if chars[start] == '\\' {
        if start + 1 >= chars.len() {
            return None;
        }
        if is_latex_letter(chars[start + 1]) {
            let mut end = start + 2;
            while end < chars.len() && is_latex_letter(chars[end]) {
                end += 1;
            }
            let token: String = chars[start..end].iter().collect();
            CONTROL_WORD_DELIMITERS
                .contains(&token.as_str())
                .then_some(end)
        } else {
            matches!(chars[start + 1], '{' | '}' | '|').then_some(start + 2)
        }
    } else {
        SINGLE_CHAR_DELIMITERS
            .contains(chars[start])
            .then_some(start + 1)
    }
}

fn match_command_word(chars: &[char], pos: usize, word: &[char]) -> bool {
    let end = pos + word.len();
    end <= chars.len()
        && &chars[pos..end] == word
        && chars.get(end).is_none_or(|&c| !is_latex_letter(c))
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum DelimCmd {
    Left,
    Right,
    Middle,
}

impl DelimCmd {
    fn len(self) -> usize {
        match self {
            DelimCmd::Left => 5,
            DelimCmd::Right => 6,
            DelimCmd::Middle => 7,
        }
    }
}

fn match_left_right_command(
    chars: &[char],
    pos: usize,
    include_middle: bool,
) -> Option<(DelimCmd, usize, bool)> {
    const LEFT: [char; 5] = ['\\', 'l', 'e', 'f', 't'];
    const RIGHT: [char; 6] = ['\\', 'r', 'i', 'g', 'h', 't'];
    const MIDDLE: [char; 7] = ['\\', 'm', 'i', 'd', 'd', 'l', 'e'];
    if pos >= chars.len() || chars[pos] != '\\' || is_escaped(chars, pos) {
        return None;
    }
    let cmd = if match_command_word(chars, pos, &LEFT) {
        DelimCmd::Left
    } else if match_command_word(chars, pos, &RIGHT) {
        DelimCmd::Right
    } else if include_middle && match_command_word(chars, pos, &MIDDLE) {
        DelimCmd::Middle
    } else {
        return None;
    };
    let cmd_end = pos + cmd.len();
    match parse_delimiter_end(chars, cmd_end) {
        Some(end) => Some((cmd, end, true)),
        None => Some((cmd, cmd_end, false)),
    }
}

fn iter_left_right_commands(chars: &[char], include_middle: bool) -> Vec<(usize, DelimCmd, usize, bool)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '\\' {
            if let Some((cmd, end, has_delim)) = match_left_right_command(chars, i, include_middle) {
                out.push((i, cmd, end, has_delim));
                i = end;
                continue;
            }
        }
        i += 1;
    }
    out
}

fn ends_with_control_word(out: &[char]) -> bool {
    let Some(&last) = out.last() else {
        return false;
    };
    if !is_latex_letter(last) {
        return false;
    }
    let mut i = out.len();
    while i > 0 && is_latex_letter(out[i - 1]) {
        i -= 1;
    }
    let mut backslashes = 0usize;
    while i > 0 && out[i - 1] == '\\' {
        backslashes += 1;
        i -= 1;
    }
    backslashes % 2 == 1
}

fn apply_delimiter_edits(
    chars: &[char],
    removed: &HashSet<usize>,
    insertions: &BTreeMap<usize, Vec<String>>,
    empty_base_positions: &HashSet<usize>,
) -> String {
    if removed.is_empty() && insertions.is_empty() {
        return chars.iter().collect();
    }
    let mut result: Vec<char> = Vec::with_capacity(chars.len());
    let mut needs_boundary_check = false;
    for (index, &ch) in chars.iter().enumerate() {
        if let Some(items) = insertions.get(&index) {
            for item in items {
                result.extend(item.chars());
            }
            needs_boundary_check = true;
        }
        if empty_base_positions.contains(&index) {
            result.push('{');
            result.push('}');
        }
        if removed.contains(&index) {
            needs_boundary_check = true;
            continue;
        }
        if needs_boundary_check && is_latex_letter(ch) && ends_with_control_word(&result) {
            result.push(' ');
        }
        result.push(ch);
        needs_boundary_check = false;
    }
    if let Some(items) = insertions.get(&chars.len()) {
        for item in items {
            result.extend(item.chars());
        }
    }
    result.into_iter().collect()
}

fn fix_left_right_delimiters(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut insertions: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for (_, _, end, has_delim) in iter_left_right_commands(&chars, false) {
        if !has_delim {
            insertions.entry(end).or_default().push(".".to_owned());
        }
    }
    apply_delimiter_edits(&chars, &HashSet::new(), &insertions, &HashSet::new())
}

fn remove_left_right_commands(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut removed = HashSet::new();
    let mut empty_base_positions = HashSet::new();
    let mut open_lefts = 0usize;
    for (pos, cmd, end, has_delim) in iter_left_right_commands(&chars, true) {
        match cmd {
            DelimCmd::Left => open_lefts += 1,
            DelimCmd::Right => open_lefts = open_lefts.saturating_sub(1),
            DelimCmd::Middle => {
                if open_lefts == 0 {
                    continue;
                }
            }
        }
        let is_same_line_null =
            has_delim && chars[end - 1] == '.' && !chars[pos..end].contains(&'\n');
        let stop = if is_same_line_null { end } else { pos + cmd.len() };
        if is_same_line_null && has_following_script(&chars, end) {
            empty_base_positions.insert(pos);
        }
        for k in pos..stop {
            removed.insert(k);
        }
    }
    apply_delimiter_edits(&chars, &removed, &BTreeMap::new(), &empty_base_positions)
}

fn find_group_end(chars: &[char], pos: usize, depth: usize, work: &mut usize) -> Result<Option<usize>, Error> {
    if depth == 0 {
        return Ok(None);
    }
    let mut current_depth = depth as isize;
    for i in pos..chars.len() {
        *work += 1;
        if *work > rapiddoc_core::resources::limit(10_000_000) {
            return Err(error(ErrorCode::ResourceLimit, "公式括号扫描超过预算"));
        }
        if chars[i] == '{' && !is_escaped(chars, i) {
            current_depth += 1;
        } else if chars[i] == '}' && !is_escaped(chars, i) {
            current_depth -= 1;
            if current_depth < depth as isize {
                return Ok(Some(i));
            }
        }
    }
    Ok(None)
}

fn count_subslice(chars: &[char], start: usize, end: usize, needle: &[char]) -> usize {
    if end <= start || end - start < needle.len() {
        return 0;
    }
    let mut count = 0;
    let mut i = start;
    while i + needle.len() <= end {
        if &chars[i..i + needle.len()] == needle {
            count += 1;
            i += needle.len();
        } else {
            i += 1;
        }
    }
    count
}

fn rfind_subslice(chars: &[char], end: usize, needle: &[char]) -> Option<usize> {
    if end < needle.len() {
        return None;
    }
    for i in (0..=end - needle.len()).rev() {
        if &chars[i..i + needle.len()] == needle {
            return Some(i);
        }
    }
    None
}

struct DelimiterPair {
    left_pos: usize,
    left_end: usize,
    left_has_delim: bool,
    left_depth: usize,
    parent_idx: Option<usize>,
    right: Option<(usize, usize, usize, bool)>,
    crosses_boundary: bool,
}

pub fn fix_left_right_pairs(latex_formula: &str) -> Result<String, Error> {
    const BEGIN_TAG: [char; 7] = ['\\', 'b', 'e', 'g', 'i', 'n', '{'];
    const END_TAG: [char; 5] = ['\\', 'e', 'n', 'd', '{'];
    let chars: Vec<char> = latex_formula.chars().collect();
    let mut brace_stack: Vec<usize> = Vec::new();
    let mut left_stack: Vec<usize> = Vec::new();
    let mut pairs: Vec<DelimiterPair> = Vec::new();
    let mut middle_spans: HashMap<usize, Vec<(usize, usize, bool)>> = HashMap::new();
    let check_boundaries = !TEX_GROUP_EXCEPTIONS.iter().any(|m| latex_formula.contains(m));

    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '\\' {
            if let Some((cmd, end, has_delim)) = match_left_right_command(&chars, i, true) {
                match cmd {
                    DelimCmd::Left => {
                        let parent = left_stack.last().copied();
                        left_stack.push(pairs.len());
                        pairs.push(DelimiterPair {
                            left_pos: i,
                            left_end: end,
                            left_has_delim: has_delim,
                            left_depth: brace_stack.len(),
                            parent_idx: parent,
                            right: None,
                            crosses_boundary: false,
                        });
                    }
                    DelimCmd::Middle => {
                        if let Some(&top) = left_stack.last() {
                            middle_spans.entry(top).or_default().push((i, end, has_delim));
                        }
                    }
                    DelimCmd::Right => {
                        if let Some(idx) = left_stack.pop() {
                            let pair = &mut pairs[idx];
                            pair.right = Some((i, end, brace_stack.len(), has_delim));
                            if check_boundaries
                                && !brace_stack.is_empty()
                                && pair.left_depth == brace_stack.len()
                                && *brace_stack.last().unwrap() > pair.left_pos
                            {
                                pair.crosses_boundary = true;
                            }
                        }
                    }
                }
                i = end;
                continue;
            }
        }
        if ch == '{' && !is_escaped(&chars, i) {
            brace_stack.push(i);
        } else if ch == '}' && !brace_stack.is_empty() && !is_escaped(&chars, i) {
            brace_stack.pop();
        } else if ch == '&' && !left_stack.is_empty() && !is_escaped(&chars, i) {
            let last_begin = rfind_subslice(&chars, i, &BEGIN_TAG);
            for &idx in &left_stack {
                let pair = &mut pairs[idx];
                if pair.left_depth > brace_stack.len()
                    || (pair.left_depth == brace_stack.len()
                        && last_begin.is_some_and(|lb| lb < pair.left_pos))
                {
                    pair.crosses_boundary = true;
                }
            }
        }
        i += 1;
    }

    let mut close_positions: Vec<Option<usize>> = vec![None; pairs.len()];
    let mut adjustments: Vec<(usize, usize, usize)> = Vec::new();
    let mut removed = HashSet::new();
    let mut empty_base_positions = HashSet::new();
    let mut work = 0usize;

    let strip_command = |pos: usize,
                         cmd_len: usize,
                         end: usize,
                         has_delim: bool,
                         removed: &mut HashSet<usize>,
                         empty_base_positions: &mut HashSet<usize>| {
        for k in pos..pos + cmd_len {
            removed.insert(k);
        }
        if has_delim && chars[end - 1] == '.' {
            removed.insert(end - 1);
            if has_following_script(&chars, end) {
                empty_base_positions.insert(pos);
            }
        }
    };

    for idx in 0..pairs.len() {
        let Some((right_pos, right_end, right_depth, right_has_delim)) = pairs[idx].right else {
            continue;
        };
        if check_boundaries
            && count_subslice(&chars, pairs[idx].left_end, right_pos, &BEGIN_TAG)
                != count_subslice(&chars, pairs[idx].left_end, right_pos, &END_TAG)
        {
            pairs[idx].crosses_boundary = true;
        }
        let left_pos = pairs[idx].left_pos;
        let left_end = pairs[idx].left_end;
        let left_has_delim = pairs[idx].left_has_delim;
        let left_depth = pairs[idx].left_depth;
        let crosses_boundary = pairs[idx].crosses_boundary;

        if left_depth == right_depth && !crosses_boundary {
            close_positions[idx] = Some(right_pos);
            continue;
        }
        let target_opt = find_group_end(&chars, left_pos, left_depth, &mut work)?;
        let null_right = right_has_delim && chars[right_end - 1] == '.';
        let nested_right =
            left_depth == 0 && right_depth > 0 && right_has_delim && brace_stack.is_empty();
        if target_opt.is_none() && !crosses_boundary && !nested_right {
            continue;
        }
        let has_script = has_following_script(&chars, right_end);
        if nested_right || crosses_boundary || (has_script && right_has_delim && !null_right) {
            strip_command(
                left_pos,
                5,
                left_end,
                left_has_delim,
                &mut removed,
                &mut empty_base_positions,
            );
            strip_command(
                right_pos,
                6,
                right_end,
                right_has_delim,
                &mut removed,
                &mut empty_base_positions,
            );
            if let Some(mids) = middle_spans.get(&idx) {
                for &(pos, end, has_delim) in mids {
                    strip_command(
                        pos,
                        7,
                        end,
                        has_delim,
                        &mut removed,
                        &mut empty_base_positions,
                    );
                }
            }
            continue;
        }
        let mut target = target_opt.unwrap();
        if has_script {
            empty_base_positions.insert(right_pos);
        }

        let mut ancestor = pairs[idx].parent_idx;
        while let Some(anc) = ancestor {
            if let Some(anc_close) = close_positions[anc] {
                if left_pos < anc_close && anc_close < target {
                    target = anc_close;
                }
            }
            if let Some(mids) = middle_spans.get(&anc) {
                for &(mid_pos, _, _) in mids {
                    if left_pos < mid_pos && mid_pos < target {
                        target = mid_pos;
                    }
                }
            }
            ancestor = pairs[anc].parent_idx;
        }
        if target > right_pos {
            for later in &pairs[idx + 1..] {
                if later.left_pos >= target {
                    break;
                }
                if later.left_pos > right_pos && later.left_depth == left_depth {
                    target = later.left_pos;
                    break;
                }
            }
        }

        adjustments.push((right_pos, right_end, target));
        close_positions[idx] = Some(target);
        if let Some(mids) = middle_spans.get(&idx) {
            for &(pos, end, has_delim) in mids {
                if pos >= target {
                    strip_command(
                        pos,
                        7,
                        end,
                        has_delim,
                        &mut removed,
                        &mut empty_base_positions,
                    );
                }
            }
        }
    }

    adjustments.sort_unstable();
    let mut insertions: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for (start, end, target) in adjustments {
        for k in start..end {
            removed.insert(k);
        }
        let slice: String = chars[start..end].iter().collect();
        insertions.entry(target).or_default().push(slice);
    }
    Ok(apply_delimiter_edits(
        &chars,
        &removed,
        &insertions,
        &empty_base_positions,
    ))
}

pub fn fix_latex_left_right(s: &str, fix_delimiter: bool) -> Result<String, Error> {
    let owned = if fix_delimiter {
        fix_left_right_delimiters(s)
    } else {
        s.to_owned()
    };
    let chars: Vec<char> = owned.chars().collect();
    let mut balance = 0isize;
    let starts_with_begin = owned.trim_start().starts_with(r"\begin{");
    for (_, cmd, _, _) in iter_left_right_commands(&chars, false) {
        balance += if cmd == DelimCmd::Left { 1 } else { -1 };
        if balance < 0 && starts_with_begin {
            return Ok(remove_left_right_commands(&owned));
        }
    }
    if balance != 0 {
        Ok(remove_left_right_commands(&owned))
    } else {
        fix_left_right_pairs(&owned)
    }
}

pub fn fix_latex_environments(s: &str) -> Result<String, Error> {
    if !s.contains(r"\begin{") && !s.contains(r"\end{") {
        return Ok(s.to_owned());
    }
    static ALIGNED_END: LazyLock<FancyRegex> =
        LazyLock::new(|| FancyRegex::new(r"\\end\{([a-zA-Z*]+)\}(?=[.,;]?\s*$)").unwrap());
    static INNER_BEGIN: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\\begin\{([^{}]+)\}").unwrap());
    static INNER_END: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\\end\{([^{}]+)\}").unwrap());
    static TAG_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\\(begin|end)\{([a-zA-Z*]+)\}").unwrap());

    let mut text = s.to_owned();
    if text.starts_with(r"\begin{aligned}") && !text.contains(r"\end{aligned}") {
        if let Some(cap) = ALIGNED_END.captures(&text).map_err(limit_err)? {
            let env = cap.get(1).unwrap().as_str();
            if ENV_TYPES.contains(&env) {
                let m = cap.get(0).unwrap();
                let inner = &text[r"\begin{aligned}".len()..m.start()];
                let mut begins: HashMap<&str, usize> = HashMap::new();
                for c in INNER_BEGIN.captures_iter(inner) {
                    *begins.entry(c.get(1).unwrap().as_str()).or_default() += 1;
                }
                let mut ends: HashMap<&str, usize> = HashMap::new();
                for c in INNER_END.captures_iter(inner) {
                    *ends.entry(c.get(1).unwrap().as_str()).or_default() += 1;
                }
                if begins == ends {
                    text = format!("{}\\end{{aligned}}{}", &text[..m.start()], &text[m.end()..]);
                }
            }
        }
    }

    let mut open_envs: Vec<String> = Vec::new();
    let mut missing_begins: Vec<String> = Vec::new();
    for cap in TAG_RE.captures_iter(&text) {
        let kind = cap.get(1).unwrap().as_str();
        let env = cap.get(2).unwrap().as_str();
        if kind == "begin" {
            open_envs.push(env.to_owned());
        } else if open_envs.is_empty() {
            missing_begins.push(env.to_owned());
        } else if open_envs.pop().as_deref() != Some(env) {
            return Ok(text);
        }
    }

    if missing_begins.is_empty() && open_envs.is_empty() {
        return Ok(text);
    }
    if missing_begins
        .iter()
        .chain(open_envs.iter())
        .any(|env| !ENV_TYPES.contains(&env.as_str()))
    {
        return Ok(text);
    }

    static FORMAT_RES: LazyLock<HashMap<&'static str, Regex>> = LazyLock::new(|| {
        ENV_TYPES
            .iter()
            .map(|&env| {
                (
                    env,
                    Regex::new(&format!(r"\\begin\{{{}\}}\{{([^}}]*)\}}", regex::escape(env)))
                        .unwrap(),
                )
            })
            .collect()
    });

    let mut prefix = String::new();
    for env in missing_begins.iter().rev() {
        let fmt = FORMAT_RES
            .get(env.as_str())
            .and_then(|re| re.captures(&text))
            .map(|c| format!("{{{}}}", &c[1]))
            .unwrap_or_else(|| if env == "array" { "{c}".to_owned() } else { String::new() });
        prefix.push_str(&format!("\\begin{{{env}}}{fmt} "));
    }
    let mut suffix = String::new();
    for env in open_envs.iter().rev() {
        suffix.push_str(&format!(" \\end{{{env}}}"));
    }
    let out = format!("{prefix}{text}{suffix}");
    check_len(&out)?;
    Ok(out)
}

pub fn fix_mathring_font_arguments(s: &str) -> Result<String, Error> {
    if !s.contains(r"\mathring") {
        return Ok(s.to_owned());
    }
    static RE: LazyLock<FancyRegex> = LazyLock::new(|| {
        FancyRegex::new(r"\\mathring(?!\s*\{)\s*(\\mathrm\s*\{[^{}]*\})").unwrap()
    });
    replace_fancy(&RE, s, |cap| {
        format!("\\mathring{{{}}}", cap.get(1).unwrap().as_str())
    })
}

pub fn remove_up_commands(s: &str) -> String {
    if !s.contains(r"\up") && !s.contains(r"\Up") {
        return s.to_owned();
    }
    static RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\\\\|\\[uU]p[A-Za-z]+").unwrap());
    RE.replace_all(s, |c: &regex::Captures<'_>| {
        let token = c.get(0).unwrap().as_str();
        UP_COMMAND_REPLACEMENTS
            .get(token)
            .cloned()
            .unwrap_or_else(|| token.to_owned())
    })
    .into_owned()
}

pub fn remove_unsupported_commands(s: &str) -> Result<String, Error> {
    static RE: LazyLock<FancyRegex> = LazyLock::new(|| {
        FancyRegex::new(
            r"\\(?:lefteqn|boldmath|ensuremath|centering|textsubscript|sides|textsl|emph|protect|null)(?![a-zA-Z])",
        )
        .unwrap()
    });
    replace_fancy(&RE, s, |_| String::new())
}

fn repair_alignment_braces(s: &str) -> Result<String, Error> {
    static ESCAPED_DOT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\\.").unwrap());
    static QUAD_AMP: LazyLock<FancyRegex> =
        LazyLock::new(|| FancyRegex::new(r"(?<!\\)\\(q?quad)\s*&").unwrap());
    static ALIGN_ENV: LazyLock<FancyRegex> = LazyLock::new(|| {
        FancyRegex::new(r"(?s)\\begin\{(array|aligned|align\*?)\}(.*?)\\end\{\1\}").unwrap()
    });
    static CELL_SPLIT: LazyLock<FancyRegex> =
        LazyLock::new(|| FancyRegex::new(r"\\\\|(?<!\\)&").unwrap());
    static BRACE_TOK: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\\.|[{}]").unwrap());

    let begins = s.matches(r"\begin{").count();
    if begins > 1 || begins != s.matches(r"\end{").count() || s.contains(r"\substack") {
        return Ok(s.to_owned());
    }
    let plain = ESCAPED_DOT.replace_all(s, "");
    let close_count = plain.matches('}').count() as isize;
    let open_count = plain.matches('{').count() as isize;
    let delta = close_count - open_count;
    if plain.contains('%') {
        return Ok(s.to_owned());
    }
    if begins == 0 && delta == 0 {
        if plain.matches('&').count() == 1 && !s.contains(r"\begin") {
            let prefix = plain.split('&').next().unwrap_or("");
            if prefix.matches('{').count() == prefix.matches('}').count() {
                return replace_fancy(&QUAD_AMP, s, |cap| {
                    format!("\\{} ", cap.get(1).unwrap().as_str())
                });
            }
        }
        return Ok(s.to_owned());
    }

    let env_cap = ALIGN_ENV.captures(s).map_err(limit_err)?;
    let (body_range, body_str) = if let Some(cap) = env_cap {
        let full = cap.get(0).unwrap();
        let body = cap.get(2).unwrap();
        let chars: Vec<char> = s.chars().collect();
        let mut work = 0;
        if delta == 0
            && ((full.start(), full.end()) != (0, s.len())
                || find_group_end(&chars, 0, 1, &mut work)?.is_none())
        {
            return Ok(s.to_owned());
        }
        (Some((body.start(), body.end())), body.as_str())
    } else if begins == 0 && delta.abs() == 1 {
        (None, s)
    } else {
        return Ok(s.to_owned());
    };

    let mut parts: Vec<String> = Vec::new();
    if body_range.is_some() {
        let mut last = 0;
        for m in CELL_SPLIT.find_iter(body_str) {
            let m = m.map_err(limit_err)?;
            parts.push(body_str[last..m.start()].to_owned());
            parts.push(m.as_str().to_owned());
            last = m.end();
        }
        parts.push(body_str[last..].to_owned());
    } else {
        parts.push(body_str.to_owned());
    }

    for i in (0..parts.len()).step_by(2) {
        let cell = &parts[i];
        let mut depth = 0usize;
        let mut extra: Vec<usize> = Vec::new();
        for m in BRACE_TOK.find_iter(cell) {
            match m.as_str() {
                "{" => depth += 1,
                "}" => {
                    if depth > 0 {
                        depth -= 1;
                    } else {
                        extra.push(m.start());
                    }
                }
                _ => {}
            }
        }
        if depth + extra.len() == 1 {
            if depth > 0 {
                parts[i].push('}');
            } else {
                let idx = extra[0];
                parts[i] = format!("{}{}", &cell[..idx], &cell[idx + 1..]);
            }
        }
    }

    let joined = parts.concat();
    let out = match body_range {
        Some((start, end)) => format!("{}{}{}", &s[..start], joined, &s[end..]),
        None => joined,
    };
    check_len(&out)?;
    Ok(out)
}

fn repair_missing_second_arguments(s: &str) -> Result<String, Error> {
    static RE: LazyLock<FancyRegex> =
        LazyLock::new(|| FancyRegex::new(r"(?<!\\)\\(?:[dt]?frac|stackrel)\s*\{").unwrap());
    let chars: Vec<char> = s.chars().collect();
    // Map byte offset -> char index for O(1) lookup.
    let mut byte_to_char = vec![0usize; s.len() + 1];
    for (ci, (bi, _)) in s.char_indices().enumerate() {
        byte_to_char[bi] = ci;
    }
    byte_to_char[s.len()] = chars.len();
    let mut work = 0usize;

    let mut out = String::with_capacity(s.len());
    let mut last = 0;
    for m in RE.find_iter(s) {
        let m = m.map_err(limit_err)?;
        out.push_str(&s[last..m.start()]);
        let after_char = byte_to_char[m.end()];
        let replaced = match find_group_end(&chars, after_char, 1, &mut work)? {
            Some(end_ci) => {
                let pos = skip_whitespace(&chars, end_ci + 1);
                pos == chars.len() || chars[pos] == '}'
            }
            None => false,
        };
        if replaced {
            out.push('{');
        } else {
            out.push_str(m.as_str());
        }
        last = m.end();
    }
    if last == 0 {
        return Ok(s.to_owned());
    }
    out.push_str(&s[last..]);
    check_len(&out)?;
    Ok(out)
}

pub fn fix_pp_formulanet_latex(input: &str) -> Result<String, Error> {
    check_len(input)?;
    if input.contains(r"\verb") {
        return Ok(input.to_owned());
    }

    static CIRCLED_NAME: LazyLock<FancyRegex> =
        LazyLock::new(|| FancyRegex::new(r"\\\\|\\circled(?=\s*\{)").unwrap());
    static PP_CMD: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\\\\|\\[A-Za-z]+|\\/").unwrap());
    static GLUED_UPPER: LazyLock<FancyRegex> = LazyLock::new(|| {
        FancyRegex::new(r"(?<!\\)\\(q?quad|in|to|sup|inf|partial)(?=[A-Z]+(?![A-Za-z]))").unwrap()
    });
    static GLUED_LOWER2: LazyLock<FancyRegex> = LazyLock::new(|| {
        FancyRegex::new(r"(?<!\\)\\(pi|rangle|q?quad|otimes|Rightarrow)(?=[a-z]{2}(?![A-Za-z]))")
            .unwrap()
    });
    static SPLIT_ARROWS: LazyLock<FancyRegex> = LazyLock::new(|| {
        FancyRegex::new(r"(?<!\\)\\(left|right)\\((?:left|right)arrows)(?![A-Za-z])").unwrap()
    });
    static AFTERGROUP_OPEN: LazyLock<FancyRegex> = LazyLock::new(|| {
        FancyRegex::new(r"(?<!\\)\\(?:mathclose\s*\\bgroup|tgroup)(?=\s*(?:\\left\b|[+-]))")
            .unwrap()
    });
    static AFTERGROUP_CLOSE: LazyLock<FancyRegex> = LazyLock::new(|| {
        FancyRegex::new(r"(?<!\\)\\aftergroup(?:\s*\\egroup(?=\s*\\right\b)|(?=\s*[+-]))").unwrap()
    });
    static HLINE_GLUED: LazyLock<FancyRegex> =
        LazyLock::new(|| FancyRegex::new(r"\\hline(?=[a-zA-Z][(_^&\s])").unwrap());
    static STRAY_CJK_SLASH: LazyLock<FancyRegex> =
        LazyLock::new(|| FancyRegex::new(r"(?<!\\)\\(?=[\u{4e00}-\u{9fff}\u{fffd}])").unwrap());
    static STRAY_BW: LazyLock<FancyRegex> =
        LazyLock::new(|| FancyRegex::new(r"(?<![\\A-Za-z])\\([Bw])(?=\s*[}(])").unwrap());
    static ESCAPED_HAT_PAIR: LazyLock<FancyRegex> =
        LazyLock::new(|| FancyRegex::new(r"(?<!\\)\\\^(?=\s*\{[^{}]*\}\s*_\s*\{)").unwrap());
    static XLEFTRIGHTARROW: LazyLock<FancyRegex> =
        LazyLock::new(|| FancyRegex::new(r"(?<!\\)\\xleftrightarrow(?=\s*\{)").unwrap());
    static TEXTSUPERSCRIPT: LazyLock<FancyRegex> =
        LazyLock::new(|| FancyRegex::new(r"(?<!\\)\\textsuperscript\s*(\{[^{}]*\})").unwrap());
    static KERN_HSPACE: LazyLock<FancyRegex> = LazyLock::new(|| {
        FancyRegex::new(
            r"(?<!\\)\\(?:kern\s*[-+]?\s*\\nulldelimiterspace(?![A-Za-z])|hspace\*\s*(?=\\text\b))",
        )
        .unwrap()
    });
    static BIG_OP: LazyLock<FancyRegex> =
        LazyLock::new(|| FancyRegex::new(r"(?<!\\)\\big\s+\\(wedge|vee|cup|cap)(?![a-zA-Z])").unwrap());
    static ATOP_GROUP: LazyLock<FancyRegex> = LazyLock::new(|| {
        FancyRegex::new(r"(?<!\\)(\\bigl\s*[\[(])(\s*\w+\s*\\atop\s+\w+\s*)(\\bigr\s*[\])])")
            .unwrap()
    });
    static TEXT_ACUTE: LazyLock<FancyRegex> = LazyLock::new(|| {
        FancyRegex::new(
            r"(?<!\\)(\\text(?:rm|tt|it)?\s*\{[^{}$\\]*)\\acute\s*\{\s*([A-Za-z])\s*\}",
        )
        .unwrap()
    });
    static TEXT_TO_MATH_FONT: LazyLock<FancyRegex> = LazyLock::new(|| {
        FancyRegex::new(
            r"(?<!\\)\\text(rm|tt|it|bf)(?=\s*\{(?:\s*(?:\\tiny\s*)?\\[A-Za-z]+\s*\}|[^{}$\\]*[_^]\s*\{))",
        )
        .unwrap()
    });
    static TEXT_NUMERIC_EQ: LazyLock<FancyRegex> = LazyLock::new(|| {
        FancyRegex::new(
            r"(?<!\\)\\text\s*(\{[\s()\d.+-]*\\(?:[A-Za-z]+\s*=|times\b)[\s()\d.+-]*(?:\^\s*\{\s*[+-]?\d+\s*\})?\s*\})",
        )
        .unwrap()
    });
    static DUP_MARKER: LazyLock<FancyRegex> =
        LazyLock::new(|| FancyRegex::new(r"(?<!\\)([_^]|\\[bB]igg?)\s+\1(?![A-Za-z])").unwrap());
    static REPEAT_SCRIPT: LazyLock<FancyRegex> = LazyLock::new(|| {
        let script = r"\s*(?:[A-Za-z0-9|]|\\[A-Za-z]+|\{(?:[^{}]|\{[^{}]*\})*\})\s*";
        FancyRegex::new(&format!(
            r"(?<!\\)([_^])({script}(?:(?!\1)[_^]{script})?(?:\\sf\s*)?)(?=\1{script})"
        ))
        .unwrap()
    });
    static BRACKET_ROW_MATH: LazyLock<FancyRegex> = LazyLock::new(|| {
        FancyRegex::new(r"(?<!\\)\\\\(?=\[[^\[\]\n()_^=;]*[()_^=;][^\[\]\n]*\])").unwrap()
    });
    static BRACKET_ROW_INT: LazyLock<FancyRegex> = LazyLock::new(|| {
        FancyRegex::new(
            r"(?<!\\)\\\\(?=\[\s*(?:[a-zA-Z]\s*\]\s*(?:,?\s*&|[_^])|[+-]?\d+\s*,\s*[+-]?\d+\s*\]))",
        )
        .unwrap()
    });
    static ESCAPED_DOT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\\.").unwrap());

    let mut s = input.to_owned();

    if s.contains(r"\circled") {
        s = replace_fancy(&CIRCLED_NAME, &s, |c| {
            let full = c.get(0).unwrap().as_str();
            if full == r"\\" {
                full.to_owned()
            } else {
                r"\textcircled".to_owned()
            }
        })?;
    }

    if s.contains('\\') {
        s = PP_CMD
            .replace_all(&s, |c: &regex::Captures<'_>| {
                let tok = c.get(0).unwrap().as_str();
                PP_COMMAND_REPLACEMENTS.get(tok).copied().unwrap_or(tok).to_owned()
            })
            .into_owned();
        s = replace_fancy(&GLUED_UPPER, &s, |c| format!("\\{} ", &c[1]))?;
        s = replace_fancy(&GLUED_LOWER2, &s, |c| format!("\\{} ", &c[1]))?;
        s = replace_fancy(&SPLIT_ARROWS, &s, |c| format!("\\{}{}", &c[1], &c[2]))?;
        if s.contains(r"\aftergroup") {
            s = replace_fancy(&AFTERGROUP_OPEN, &s, |_| " ".to_owned())?;
            s = replace_fancy(&AFTERGROUP_CLOSE, &s, |_| " ".to_owned())?;
        }
        if s.contains(r"\begin{array}") {
            s = replace_fancy(&HLINE_GLUED, &s, |_| r"\hline ".to_owned())?;
        }
        s = replace_fancy(&STRAY_CJK_SLASH, &s, |_| String::new())?;
    }

    let check_groups = !TEX_GROUP_EXCEPTIONS.iter().any(|m| s.contains(m));
    if check_groups && s.contains('\\') {
        s = replace_fancy(&STRAY_BW, &s, |c| c[1].to_owned())?;
        s = replace_fancy(&ESCAPED_HAT_PAIR, &s, |_| "^".to_owned())?;
    }

    if s.contains('\\') {
        if s.contains(r"\xleftrightarrow") {
            s = replace_fancy(&XLEFTRIGHTARROW, &s, |_| {
                r"\mathop{\longleftrightarrow}\limits^".to_owned()
            })?;
        }
        if s.contains(r"\textsuperscript") {
            s = replace_fancy(&TEXTSUPERSCRIPT, &s, |c| format!("{{{{}}^{}}}", &c[1]))?;
        }
        if s.contains(r"\kern") || s.contains(r"\hspace") {
            s = replace_fancy(&KERN_HSPACE, &s, |_| " ".to_owned())?;
        }
        if s.contains(r"\big") {
            s = replace_fancy(&BIG_OP, &s, |c| format!("\\big{}", &c[1]))?;
        }
        if s.matches(r"\atop").count() > 1 {
            s = replace_fancy(&ATOP_GROUP, &s, |c| format!("{}{{{}}}{}", &c[1], &c[2], &c[3]))?;
        }
        if s.contains(r"\acute") {
            s = replace_fancy(&TEXT_ACUTE, &s, |c| format!("{}\\'{{{}}}", &c[1], &c[2]))?;
        }
        if s.contains(r"\text") {
            s = replace_fancy(&TEXT_TO_MATH_FONT, &s, |c| format!("\\math{}", &c[1]))?;
            s = replace_fancy(&TEXT_NUMERIC_EQ, &s, |c| c[1].to_owned())?;
        }
    }

    if s.contains('_') || s.contains('^') || s.contains(r"\big") || s.contains(r"\Big") {
        s = replace_fancy(&DUP_MARKER, &s, |c| c[1].to_owned())?;
    }
    if s.contains('_') || s.contains('^') {
        s = replace_fancy(&REPEAT_SCRIPT, &s, |c| format!("{}{}{{}}", &c[1], &c[2]))?;
    }
    if s.contains(r"\\") {
        s = replace_fancy(&BRACKET_ROW_MATH, &s, |_| r"\\{}".to_owned())?;
        s = replace_fancy(&BRACKET_ROW_INT, &s, |_| r"\\{}".to_owned())?;
    }

    if s.contains('{') || s.contains('}') || s.contains('&') {
        s = repair_alignment_braces(&s)?;
    }

    if check_groups && (s.contains("frac") || s.contains(r"\stackrel")) {
        let plain = ESCAPED_DOT.replace_all(&s, "");
        if plain.matches('{').count() == plain.matches('}').count() {
            s = repair_missing_second_arguments(&s)?;
        }
    }

    s = fix_latex_left_right(&s, false)?;
    s = fix_latex_environments(&s)?;
    s = fix_mathring_font_arguments(&s)?;
    s = remove_up_commands(&s);
    s = remove_unsupported_commands(&s)?;
    check_len(&s)?;
    Ok(s)
}
