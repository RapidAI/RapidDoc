//! RapidFormula-PDF ONNX inference, constrained Chu-Liu-Edmonds MST decoding,
//! and MathJax/KaTeX-safe LaTeX serialization.
//! Mirrors `rapid_doc/model/formula/rapid_formula_pdf.py` (Apache-2.0).

use rapiddoc_core::{Error, ErrorCode};
use regex::{Captures, Regex};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;
use unicode_normalization::UnicodeNormalization;

pub const DEFAULT_MIN_CONF: f64 = 0.15;
pub const DEFAULT_MAX_NODES: usize = 220;
pub const DEFAULT_PAD_PT: f64 = 1.5;

pub const RELATIONS: [&str; 19] = [
    "root",      // 0
    "right",     // 1
    "after",     // 2
    "sup",       // 3
    "sub",       // 4
    "above",     // 5
    "below",     // 6
    "num",       // 7
    "den",       // 8
    "radicand",  // 9
    "index",     // 10
    "accentee",  // 11
    "overbase",  // 12
    "underbase", // 13
    "extend",    // 14
    "lfence",    // 15
    "rfence",    // 16
    "cellr",     // 17
    "celld",     // 18
];

const REL_ROOT: usize = 0;
const REL_EXTEND: usize = 14;
const REL_CELLR: usize = 17;
const REL_CELLD: usize = 18;

pub const KINDS: [&str; 17] = [
    "char",
    "text",
    "cjk",
    "bar",
    "rad",
    "accent",
    "botaccent",
    "over",
    "under",
    "fence_l",
    "fence_m",
    "fence_r",
    "atop",
    "empty",
    "brace_over",
    "brace_under",
    "op",
];

pub const FONT_CMDS: [&str; 11] = [
    "",
    "mathrm",
    "mathbf",
    "mathit",
    "mathsf",
    "mathtt",
    "mathbb",
    "mathcal",
    "mathscr",
    "mathfrak",
    "boldsymbol",
];

pub const ENVS: [&str; 13] = [
    "",
    "aligned",
    "gathered",
    "cases",
    "matrix",
    "pmatrix",
    "bmatrix",
    "Bmatrix",
    "vmatrix",
    "Vmatrix",
    "smallmatrix",
    "array",
    "substack",
];

const CHAR_ROOT: i64 = 1;
const CHAR_SLOT: i64 = 2;
const CHAR_RULE: i64 = 3;
const CHAR_MISSING: i64 = 4;
const CHAR_CJK: i64 = 5;
const CHAR_BASE: usize = 6;

pub const CANONICAL_SYMBOLS: [&str; 265] = [
    "<PASSTHROUGH>",
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s",
    "t", "u", "v", "w", "x", "y", "z",
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S",
    "T", "U", "V", "W", "X", "Y", "Z",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    r"\alpha", r"\beta", r"\gamma", r"\delta", r"\epsilon", r"\varepsilon",
    r"\zeta", r"\eta", r"\theta", r"\vartheta", r"\iota", r"\kappa",
    r"\lambda", r"\mu", r"\nu", r"\xi", r"\pi", r"\varpi",
    r"\rho", r"\varrho", r"\sigma", r"\varsigma", r"\tau", r"\upsilon",
    r"\phi", r"\varphi", r"\chi", r"\psi", r"\omega",
    r"\Gamma", r"\Delta", r"\Theta", r"\Lambda", r"\Xi", r"\Pi",
    r"\Sigma", r"\Upsilon", r"\Phi", r"\Psi", r"\Omega",
    "+", "-", r"\pm", r"\mp", r"\times", r"\div", r"\cdot", r"\ast",
    r"\star", r"\circ", r"\bullet", r"\oplus", r"\ominus", r"\otimes",
    r"\oslash", r"\odot", r"\cap", r"\cup", r"\vee", r"\wedge",
    r"\setminus", r"\wr", r"\dagger", r"\ddagger", r"\triangleleft", r"\triangleright",
    "=", "<", ">", r"\le", r"\ge", r"\neq", r"\approx", r"\equiv",
    r"\sim", r"\simeq", r"\cong", r"\propto", r"\ll", r"\gg",
    r"\subset", r"\supset", r"\subseteq", r"\supseteq", r"\in", r"\ni",
    r"\notin", r"\perp", r"\parallel", r"\mid", r"\vdash", r"\models",
    r"\prec", r"\succ", r"\preceq", r"\succeq", r"\asymp", r"\doteq",
    r"\leftarrow", r"\rightarrow", r"\leftrightarrow",
    r"\Leftarrow", r"\Rightarrow", r"\Leftrightarrow",
    r"\uparrow", r"\downarrow", r"\mapsto", r"\to", r"\gets",
    r"\longrightarrow", r"\longleftarrow", r"\Longrightarrow", r"\Longleftarrow",
    r"\hookrightarrow", r"\rightharpoonup", r"\nearrow", r"\searrow",
    r"\sum", r"\prod", r"\coprod", r"\int", r"\iint", r"\iiint", r"\oint",
    r"\bigcup", r"\bigcap", r"\bigoplus", r"\bigotimes", r"\bigvee", r"\bigwedge",
    "(", ")", "[", "]", r"\{", r"\}", "|", r"\|",
    r"\langle", r"\rangle", r"\lfloor", r"\rfloor", r"\lceil", r"\rceil",
    "/", r"\backslash", ",", ".", ";", ":", "!", "?", "'",
    r"\ldots", r"\cdots", r"\vdots", r"\ddots", r"\dots",
    r"\hat", r"\tilde", r"\bar", r"\vec", r"\dot", r"\ddot", r"\check",
    r"\breve", r"\acute", r"\grave", r"\widehat", r"\widetilde",
    r"\infty", r"\partial", r"\nabla", r"\forall", r"\exists", r"\neg",
    r"\emptyset", r"\varnothing", r"\aleph", r"\hbar", r"\ell", r"\wp",
    r"\Re", r"\Im", r"\angle", r"\triangle", r"\square", r"\prime",
    r"\top", r"\bot", r"\flat", r"\natural", r"\sharp", r"\clubsuit",
    r"\sqrt", r"\degree", "%", "&", "#", "$", "_", "^",
];

fn unicode_to_latex(ch: &str) -> Option<&'static str> {
    Some(match ch {
        "\u{03b1}" => r"\alpha", "\u{03b2}" => r"\beta", "\u{03b3}" => r"\gamma",
        "\u{03b4}" => r"\delta", "\u{03b5}" => r"\varepsilon", "\u{03f5}" => r"\epsilon",
        "\u{03b6}" => r"\zeta", "\u{03b7}" => r"\eta", "\u{03b8}" => r"\theta",
        "\u{03d1}" => r"\vartheta", "\u{03b9}" => r"\iota", "\u{03ba}" => r"\kappa",
        "\u{03bb}" => r"\lambda", "\u{03bc}" => r"\mu", "\u{03bd}" => r"\nu",
        "\u{03be}" => r"\xi", "\u{03c0}" => r"\pi", "\u{03d6}" => r"\varpi",
        "\u{03c1}" => r"\rho", "\u{03f1}" => r"\varrho", "\u{03c3}" => r"\sigma",
        "\u{03c2}" => r"\varsigma", "\u{03c4}" => r"\tau", "\u{03c5}" => r"\upsilon",
        "\u{03c6}" => r"\varphi", "\u{03d5}" => r"\phi", "\u{03c7}" => r"\chi",
        "\u{03c8}" => r"\psi", "\u{03c9}" => r"\omega",
        "\u{0393}" => r"\Gamma", "\u{0394}" => r"\Delta", "\u{0398}" => r"\Theta",
        "\u{039b}" => r"\Lambda", "\u{039e}" => r"\Xi", "\u{03a0}" => r"\Pi",
        "\u{03a3}" => r"\Sigma", "\u{03a5}" => r"\Upsilon", "\u{03a6}" => r"\Phi",
        "\u{03a8}" => r"\Psi", "\u{03a9}" => r"\Omega",
        "\u{2212}" => "-", "\u{00b1}" => r"\pm", "\u{2213}" => r"\mp",
        "\u{00d7}" => r"\times", "\u{00f7}" => r"\div", "\u{22c5}" => r"\cdot",
        "\u{00b7}" => r"\cdot", "\u{2217}" => r"\ast", "\u{2218}" => r"\circ",
        "\u{2219}" => r"\bullet", "\u{2295}" => r"\oplus", "\u{2296}" => r"\ominus",
        "\u{2297}" => r"\otimes", "\u{2298}" => r"\oslash", "\u{2299}" => r"\odot",
        "\u{2229}" => r"\cap", "\u{222a}" => r"\cup", "\u{2228}" => r"\vee",
        "\u{2227}" => r"\wedge", "\u{2216}" => r"\setminus", "\u{2264}" => r"\le",
        "\u{2265}" => r"\ge", "\u{2260}" => r"\neq", "\u{2248}" => r"\approx",
        "\u{2261}" => r"\equiv", "\u{223c}" => r"\sim", "\u{2243}" => r"\simeq",
        "\u{2245}" => r"\cong", "\u{221d}" => r"\propto", "\u{226a}" => r"\ll",
        "\u{226b}" => r"\gg", "\u{2282}" => r"\subset", "\u{2283}" => r"\supset",
        "\u{2286}" => r"\subseteq", "\u{2287}" => r"\supseteq", "\u{2208}" => r"\in",
        "\u{220b}" => r"\ni", "\u{2209}" => r"\notin", "\u{22a5}" => r"\perp",
        "\u{2225}" => r"\parallel", "\u{2223}" => r"\mid", "\u{22a2}" => r"\vdash",
        "\u{22a8}" => r"\models", "\u{227a}" => r"\prec", "\u{227b}" => r"\succ",
        "\u{227c}" => r"\preceq", "\u{227d}" => r"\succeq",
        "\u{2190}" => r"\leftarrow", "\u{2192}" => r"\rightarrow", "\u{2194}" => r"\leftrightarrow",
        "\u{21d0}" => r"\Leftarrow", "\u{21d2}" => r"\Rightarrow", "\u{21d4}" => r"\Leftrightarrow",
        "\u{2191}" => r"\uparrow", "\u{2193}" => r"\downarrow", "\u{21a6}" => r"\mapsto",
        "\u{2211}" => r"\sum", "\u{220f}" => r"\prod", "\u{2210}" => r"\coprod",
        "\u{222b}" => r"\int", "\u{222c}" => r"\iint", "\u{222d}" => r"\iiint",
        "\u{222e}" => r"\oint", "\u{22c3}" => r"\bigcup", "\u{22c2}" => r"\bigcap",
        "\u{2a01}" => r"\bigoplus", "\u{2a02}" => r"\bigotimes",
        "\u{27e8}" => r"\langle", "\u{27e9}" => r"\rangle",
        "\u{2329}" => r"\langle", "\u{232a}" => r"\rangle",
        "\u{230a}" => r"\lfloor", "\u{230b}" => r"\rfloor",
        "\u{2308}" => r"\lceil", "\u{2309}" => r"\rceil",
        "\u{2016}" => r"\|", "\u{221e}" => r"\infty", "\u{2202}" => r"\partial",
        "\u{2207}" => r"\nabla", "\u{2200}" => r"\forall", "\u{2203}" => r"\exists",
        "\u{00ac}" => r"\neg", "\u{2205}" => r"\emptyset", "\u{2135}" => r"\aleph",
        "\u{210f}" => r"\hbar", "\u{2113}" => r"\ell", "\u{2118}" => r"\wp",
        "\u{211c}" => r"\Re", "\u{2111}" => r"\Im", "\u{2220}" => r"\angle",
        "\u{2032}" => r"\prime", "\u{22a4}" => r"\top", "\u{221a}" => r"\sqrt",
        "\u{2026}" => r"\ldots", "\u{22ef}" => r"\cdots", "\u{22ee}" => r"\vdots",
        "\u{22f1}" => r"\ddots", "\u{00b0}" => r"^{\circ}",
        "\u{2206}" => r"\Delta", "\u{2126}" => r"\Omega", "\u{00b5}" => r"\mu",
        _ => return None,
    })
}

fn accent_cmd(ch: &str) -> Option<&'static str> {
    Some(match ch {
        "^" | "\u{02c6}" | "\u{0302}" => r"\hat",
        "~" | "\u{02dc}" | "\u{0303}" => r"\tilde",
        "\u{00af}" | "\u{0304}" | "-" => r"\bar",
        "\u{2192}" | "\u{20d7}" => r"\vec",
        "\u{02d9}" | "\u{0307}" => r"\dot",
        "\u{00a8}" | "\u{0308}" => r"\ddot",
        "\u{02c7}" | "\u{030c}" => r"\check",
        "\u{02d8}" | "\u{0306}" => r"\breve",
        "\u{00b4}" | "\u{0301}" => r"\acute",
        "`" | "\u{0300}" => r"\grave",
        _ => return None,
    })
}

fn is_named_op(s: &str) -> bool {
    matches!(
        s,
        "sin" | "cos" | "tan" | "cot" | "sec" | "csc"
            | "arcsin" | "arccos" | "arctan"
            | "sinh" | "cosh" | "tanh"
            | "log" | "ln" | "exp"
            | "lim" | "limsup" | "liminf"
            | "sup" | "inf" | "max" | "min"
            | "arg" | "det" | "dim" | "ker" | "Pr" | "gcd"
    )
}

fn escape_text_char(ch: &str) -> String {
    match ch {
        "#" => r"\#".into(),
        "$" => r"\$".into(),
        "%" => r"\%".into(),
        "&" => r"\&".into(),
        "_" => r"\_".into(),
        "{" => r"\{".into(),
        "}" => r"\}".into(),
        "\\" => r"\textbackslash{}".into(),
        "^" => r"\^{}".into(),
        "~" => r"\~{}".into(),
        other => other.into(),
    }
}

fn escape_math_special(s: &str) -> Option<&'static str> {
    Some(match s {
        "%" => r"\%",
        "#" => r"\#",
        "$" => r"\$",
        "&" => r"\&",
        "_" => r"\_",
        "^" => r"\^{}",
        "~" => r"\sim",
        r"\degree" => r"^{\circ}",
        _ => return None,
    })
}

fn is_valid_delimiter(s: &str) -> bool {
    matches!(
        s,
        "(" | ")" | "[" | "]" | r"\{" | r"\}" | "|" | r"\|" | "/" | r"\backslash" | "."
            | r"\langle" | r"\rangle" | r"\lfloor" | r"\rfloor" | r"\lceil" | r"\rceil"
            | r"\uparrow" | r"\downarrow" | "<" | ">"
    )
}

fn is_unary_math_cmd(s: &str) -> bool {
    matches!(
        s,
        r"\sqrt" | r"\hat" | r"\tilde" | r"\bar" | r"\vec" | r"\dot" | r"\ddot"
            | r"\check" | r"\breve" | r"\acute" | r"\grave" | r"\widehat" | r"\widetilde"
    )
}

pub fn is_cjk_char(ch: &str) -> bool {
    let Some(c) = ch.chars().next() else {
        return false;
    };
    let cp = c as u32;
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0x3000..=0x303F).contains(&cp)
        || (0xFF00..=0xFFEF).contains(&cp)
}

fn is_protected_cjk(ch: &str) -> bool {
    let Some(c) = ch.chars().next() else {
        return false;
    };
    let cp = c as u32;
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || cp == 0x3001
        || cp == 0x3002
}

pub fn is_missing_char(ch: &str) -> bool {
    let Some(c) = ch.chars().next() else {
        return true;
    };
    let cp = c as u32;
    cp < 0x20 || cp == 0xFFFD || (0xE000..=0xF8FF).contains(&cp) || cp >= 0xF0000
}

fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Input primitive node for `Model::recognize_pdf_formula`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PdfFormulaNode {
    pub ch: String,
    pub font: String,
    pub size: f32,
    pub flags: i32,
    pub bbox: [f32; 4],
    pub is_rule: bool,
}

/// Result of running `RapidFormula-PDF` on a single formula region.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PdfFormulaPrediction {
    pub latex: String,
    pub ok: bool,
    pub min_conf: f64,
    pub mean_conf: f64,
    pub reason: &'static str,
}

#[derive(Debug, Clone)]
pub struct PdfFormulaMeta {
    pub n_slots: usize,
    pub n_char_vocab: usize,
    pub bmp_size: usize,
    pub vocab: HashMap<String, i64>,
}

impl PdfFormulaMeta {
    pub fn from_json_strings(config_str: &str, vocab_str: &str) -> Result<Self, Error> {
        let cfg: serde_json::Value = serde_json::from_str(config_str).map_err(|e| Error {
            code: ErrorCode::InvalidInput,
            message: e.to_string(),
        })?;
        let vocab: HashMap<String, i64> = serde_json::from_str(vocab_str).map_err(|e| Error {
            code: ErrorCode::InvalidInput,
            message: e.to_string(),
        })?;
        Ok(Self {
            n_slots: cfg["n_slots"].as_u64().unwrap_or(12) as usize,
            n_char_vocab: cfg["n_char_vocab"].as_u64().unwrap_or(512) as usize,
            bmp_size: cfg["bmp_size"].as_u64().unwrap_or(24) as usize,
            vocab,
        })
    }
}

fn font_flags_from_meta(font_name: &str, pdf_flags: i32, is_rule: bool, is_cjk: bool) -> [f32; 14] {
    let mut f = font_name.to_ascii_lowercase();
    if let Some((_, rest)) = f.split_once('+') {
        f = rest.to_owned();
    }
    let has = |keys: &[&str]| keys.iter().any(|k| f.contains(k));
    let mut out = [0.0f32; 14];
    out[0] = if (pdf_flags & 2) != 0 || has(&["ital", "mi", "sl", "obliq"]) { 1.0 } else { 0.0 };
    out[1] = if (pdf_flags & 16) != 0 || has(&["bold", "bx", "mb", "bf", "heavy"]) { 1.0 } else { 0.0 };
    out[2] = if has(&["cal", "cmsy", "script", "scr", "rsf", "eusb"]) { 1.0 } else { 0.0 };
    out[3] = if has(&["msbm", "bb", "doublestruck", "blackboard"]) { 1.0 } else { 0.0 };
    out[4] = if has(&["frak", "eufm"]) { 1.0 } else { 0.0 };
    out[5] = if has(&["sans", "sf", "cmss", "helv", "arial", "simhei"]) { 1.0 } else { 0.0 };
    out[6] = if (pdf_flags & 1) != 0 || has(&["mono", "tt", "cmtt", "cour"]) { 1.0 } else { 0.0 };
    out[7] = if has(&["sym", "cmsy", "msam", "msbm", "mtsyn"]) { 1.0 } else { 0.0 };
    out[8] = if has(&["ex", "cmex", "mtex", "blex"]) { 1.0 } else { 0.0 };
    out[9] = if has(&["cmmi", "mtmi", "math", "cambria", "stix"]) { 1.0 } else { 0.0 };
    out[10] = if has(&["cmr", "rm", "roman", "times", "palatino", "serif", "simsun"]) { 1.0 } else { 0.0 };
    out[11] = if has(&["5", "6", "7", "8"]) { 1.0 } else { 0.0 };
    out[12] = if is_rule { 1.0 } else { 0.0 };
    out[13] = if is_cjk { 1.0 } else { 0.0 };
    out
}

fn char_to_id(ch: &str, is_rule: bool, vocab: &HashMap<String, i64>, n_char_vocab: usize) -> i64 {
    if is_rule {
        return CHAR_RULE;
    }
    if is_missing_char(ch) {
        return CHAR_MISSING;
    }
    if is_cjk_char(ch) {
        return CHAR_CJK;
    }
    if let Some(&id) = vocab.get(ch) {
        return id;
    }
    let bucket_base = (CHAR_BASE + vocab.len()).max(n_char_vocab.saturating_sub(128));
    let n_buckets = n_char_vocab.saturating_sub(bucket_base).max(1);
    (bucket_base + (crc32_ieee(ch.as_bytes()) as usize % n_buckets)) as i64
}

#[inline]
fn slog1p(x: f32) -> f32 {
    if x > 0.0 {
        x.ln_1p()
    } else if x < 0.0 {
        -(-x).ln_1p()
    } else {
        0.0
    }
}

fn median_f32(mut vals: Vec<f32>) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

pub struct SequenceTensors {
    pub seq_len: usize,
    pub bmp_size: usize,
    pub char_ids: Vec<i64>,
    pub node_feats: Vec<f32>,
    pub glyph_bmps: Vec<f32>,
    pub pair_feats: Vec<f32>,
    pub valid_mask: Vec<bool>,
}

pub fn build_sequence_tensors(
    nodes: &[PdfFormulaNode],
    bmps: &[u8],
    vocab: &HashMap<String, i64>,
    n_slots: usize,
    n_char_vocab: usize,
    bmp_size: usize,
) -> SequenceTensors {
    let n = nodes.len();
    let seq_len = 1 + n_slots + n;

    let mut char_ids = vec![0i64; seq_len];
    char_ids[0] = CHAR_ROOT;
    for k in 0..n_slots {
        char_ids[1 + k] = CHAR_SLOT;
    }

    let mut node_feats = vec![0.0f32; seq_len * 28];
    let mut glyph_bmps = vec![0.0f32; seq_len * bmp_size * bmp_size];
    let mut boxes = vec![[0.0f32; 4]; seq_len];
    let mut sizes = vec![1.0f32; seq_len];

    if n == 0 {
        return SequenceTensors {
            seq_len,
            bmp_size,
            char_ids,
            node_feats,
            glyph_bmps,
            pair_feats: vec![0.0f32; seq_len * seq_len * 16],
            valid_mask: vec![true; seq_len],
        };
    }

    let glyph_sizes: Vec<f32> = nodes
        .iter()
        .filter(|nd| !nd.is_rule && nd.size > 0.0)
        .map(|nd| nd.size)
        .collect();
    let em = if glyph_sizes.is_empty() {
        10.0f32
    } else {
        median_f32(glyph_sizes).max(2.0)
    };

    let eq_x0 = nodes.iter().map(|nd| nd.bbox[0]).fold(f32::INFINITY, f32::min);
    let eq_y0 = nodes.iter().map(|nd| nd.bbox[1]).fold(f32::INFINITY, f32::min);
    let eq_x1 = nodes.iter().map(|nd| nd.bbox[2]).fold(f32::NEG_INFINITY, f32::max);
    let eq_y1 = nodes.iter().map(|nd| nd.bbox[3]).fold(f32::NEG_INFINITY, f32::max);
    let cy_med = median_f32(
        nodes
            .iter()
            .map(|nd| (nd.bbox[1] + nd.bbox[3]) * 0.5)
            .collect(),
    );
    let eq_w = ((eq_x1 - eq_x0) / em).max(1e-3);
    let eq_h = ((eq_y1 - eq_y0) / em).max(1e-3);

    boxes[0] = [0.0, (eq_y0 - cy_med) / em, eq_w, (eq_y1 - cy_med) / em];
    sizes[0] = 1.0;

    let mut order_x: Vec<usize> = (0..n).collect();
    order_x.sort_by(|&a, &b| nodes[a].bbox[0].total_cmp(&nodes[b].bbox[0]));
    let mut ranks = vec![0.0f32; n];
    let denom = (n.saturating_sub(1)).max(1) as f32;
    for (rank, &idx) in order_x.iter().enumerate() {
        ranks[idx] = rank as f32 / denom;
    }

    let bmp_stride = bmp_size * bmp_size;
    for (i, nd) in nodes.iter().enumerate() {
        let pos = 1 + n_slots + i;
        let is_cjk = !nd.is_rule && is_cjk_char(&nd.ch);
        char_ids[pos] = char_to_id(&nd.ch, nd.is_rule, vocab, n_char_vocab);

        let ff = font_flags_from_meta(&nd.font, nd.flags, nd.is_rule, is_cjk);
        let x0 = (nd.bbox[0] - eq_x0) / em;
        let y0 = (nd.bbox[1] - cy_med) / em;
        let x1 = (nd.bbox[2] - eq_x0) / em;
        let y1 = (nd.bbox[3] - cy_med) / em;
        let w = (x1 - x0).max(1e-3);
        let h = (y1 - y0).max(1e-3);
        let cx = (x0 + x1) * 0.5;
        let cy = (y0 + y1) * 0.5;
        let sz = ((if nd.size > 0.0 { nd.size } else { em }) / em).max(1e-2);

        boxes[pos] = [x0, y0, x1, y1];
        sizes[pos] = sz;

        let nf = &mut node_feats[pos * 28..(pos + 1) * 28];
        nf[..14].copy_from_slice(&ff);
        nf[14..].copy_from_slice(&[
            x0 * 0.1,
            y0 * 0.1,
            x1 * 0.1,
            y1 * 0.1,
            w.ln(),
            h.ln(),
            cx * 0.1,
            cy * 0.1,
            sz.ln(),
            if nd.is_rule { 1.0 } else { 0.0 },
            (w / h).ln(),
            ranks[i],
            cx / eq_w,
            (cy - boxes[0][1]) / eq_h,
        ]);

        if !nd.is_rule {
            let src_start = i * bmp_stride;
            if src_start + bmp_stride <= bmps.len() {
                let dst = &mut glyph_bmps[pos * bmp_stride..(pos + 1) * bmp_stride];
                for (d, &b) in dst.iter_mut().zip(&bmps[src_start..src_start + bmp_stride]) {
                    *d = b as f32 / 255.0;
                }
            }
        }
    }

    let mut pair_feats = vec![0.0f32; seq_len * seq_len * 16];
    let is_slot = |idx: usize| idx >= 1 && idx < 1 + n_slots;
    for i in 0..seq_len {
        let [x0i, y0i, x1i, y1i] = boxes[i];
        let wi = (x1i - x0i).max(1e-3);
        let hi = (y1i - y0i).max(1e-3);
        let cxi = (x0i + x1i) * 0.5;
        let cyi = (y0i + y1i) * 0.5;
        let szi = sizes[i];
        let slot_i = is_slot(i);

        for j in 0..seq_len {
            let [x0j, y0j, x1j, y1j] = boxes[j];
            let wj = (x1j - x0j).max(1e-3);
            let hj = (y1j - y0j).max(1e-3);
            let cxj = (x0j + x1j) * 0.5;
            let cyj = (y0j + y1j) * 0.5;
            let szj = sizes[j];
            let slot_j = is_slot(j);

            let base = (i * seq_len + j) * 16;
            if !slot_i && !slot_j {
                let inter_x = (x1i.min(x1j) - x0i.max(x0j)).max(0.0);
                let inter_y = (y1i.min(y1j) - y0i.max(y0j)).max(0.0);
                pair_feats[base] = slog1p(cxi - cxj);
                pair_feats[base + 1] = slog1p(cyi - cyj);
                pair_feats[base + 2] = slog1p(x0i - x1j);
                pair_feats[base + 3] = slog1p(x0j - x1i);
                pair_feats[base + 4] = slog1p(y0i - y1j);
                pair_feats[base + 5] = slog1p(y0j - y1i);
                pair_feats[base + 6] = slog1p(y0i - y0j);
                pair_feats[base + 7] = slog1p(y1i - y1j);
                pair_feats[base + 8] = inter_x / wi.min(wj);
                pair_feats[base + 9] = inter_y / hi.min(hj);
                pair_feats[base + 10] = (szi / szj).ln();
                pair_feats[base + 11] = (hi / hj).ln();
            }
            if i == 0 {
                pair_feats[base + 12] = 1.0;
            }
            if j == 0 {
                pair_feats[base + 13] = 1.0;
            }
            if slot_i {
                pair_feats[base + 14] = 1.0;
            }
            if slot_j {
                pair_feats[base + 15] = 1.0;
            }
        }
    }

    SequenceTensors {
        seq_len,
        bmp_size,
        char_ids,
        node_feats,
        glyph_bmps,
        pair_feats,
        valid_mask: vec![true; seq_len],
    }
}

// ---------------------------------------------------------------------------
// Constrained Chu-Liu-Edmonds MST decoder
// ---------------------------------------------------------------------------

fn log_softmax_slice(src: &[f64], dst: &mut [f64]) {
    let m = src.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0f64;
    for (d, &x) in dst.iter_mut().zip(src.iter()) {
        let v = (x - m).exp();
        *d = x - m;
        sum += v;
    }
    let log_sum = (sum + 1e-12).ln();
    for d in dst.iter_mut() {
        *d -= log_sum;
    }
}

fn chu_liu_edmonds(scores: &[f64], n: usize) -> Vec<isize> {
    if n <= 1 {
        return vec![-1; n];
    }
    let mut sc = scores.to_vec();
    for i in 0..n {
        sc[i * n + i] = -1e9;
    }
    for j in 0..n {
        sc[j] = -1e9;
    }

    let mut parents = vec![-1isize; n];
    for i in 1..n {
        let mut best_j = 0usize;
        let mut best_v = sc[i * n];
        for j in 1..n {
            let v = sc[i * n + j];
            if v > best_v {
                best_v = v;
                best_j = j;
            }
        }
        parents[i] = best_j as isize;
    }

    let mut visited = vec![0u8; n];
    let mut cycle_nodes: Option<Vec<usize>> = None;
    for start in 1..n {
        if visited[start] != 0 {
            continue;
        }
        let mut path_idx: HashMap<usize, usize> = HashMap::new();
        let mut path: Vec<usize> = Vec::new();
        let mut cur = start;
        while cur != 0 && visited[cur] == 0 {
            if let Some(&pos) = path_idx.get(&cur) {
                cycle_nodes = Some(path[pos..].to_vec());
                break;
            }
            path_idx.insert(cur, path.len());
            path.push(cur);
            cur = parents[cur] as usize;
        }
        for v in path {
            visited[v] = 1;
        }
        if cycle_nodes.is_some() {
            break;
        }
    }

    let Some(cycle_nodes) = cycle_nodes else {
        return parents;
    };

    let mut in_cycle = vec![false; n];
    for &v in &cycle_nodes {
        in_cycle[v] = true;
    }
    let cycle_id = 1usize;
    let mut old_to_new = vec![0usize; n];
    let mut new_to_old: Vec<isize> = vec![0, -1];
    let mut nxt = 2usize;
    for i in 1..n {
        if in_cycle[i] {
            old_to_new[i] = cycle_id;
        } else {
            old_to_new[i] = nxt;
            new_to_old.push(i as isize);
            nxt += 1;
        }
    }

    let m = nxt;
    let mut contracted = vec![-1e9f64; m * m];
    let mut best_in_node = vec![-1isize; m];
    let mut best_out_parent = vec![-1isize; m];
    let cycle_weight_sum: f64 = cycle_nodes
        .iter()
        .map(|&v| sc[v * n + parents[v] as usize])
        .sum();

    for v in 1..n {
        let nv = old_to_new[v];
        for u in 0..n {
            let nu = old_to_new[u];
            if nv == nu {
                continue;
            }
            if !in_cycle[v] && !in_cycle[u] {
                contracted[nv * m + nu] = sc[v * n + u];
            } else if in_cycle[v] && !in_cycle[u] {
                let w = sc[v * n + u] - sc[v * n + parents[v] as usize] + cycle_weight_sum;
                if w > contracted[cycle_id * m + nu] {
                    contracted[cycle_id * m + nu] = w;
                    best_in_node[nu] = v as isize;
                }
            } else if !in_cycle[v] && in_cycle[u] {
                let w = sc[v * n + u];
                if w > contracted[nv * m + cycle_id] {
                    contracted[nv * m + cycle_id] = w;
                    best_out_parent[nv] = u as isize;
                }
            }
        }
    }

    let c_parents = chu_liu_edmonds(&contracted, m);

    let mut res = parents;
    let enter_parent_new = c_parents[cycle_id] as usize;
    let enter_parent_old = new_to_old[enter_parent_new];
    let kick_node = best_in_node[enter_parent_new] as usize;
    res[kick_node] = enter_parent_old;

    for nv in 2..m {
        let v_old = new_to_old[nv] as usize;
        let pu_new = c_parents[nv] as usize;
        if pu_new == cycle_id {
            res[v_old] = best_out_parent[nv];
        } else {
            res[v_old] = new_to_old[pu_new];
        }
    }
    res[0] = -1;
    res
}

fn decode_tree_with_confidence(
    arc_logits: &[f32],
    rel_logits: &[f32],
    seq_len: usize,
    n_rels: usize,
    active_indices: &[usize],
    constrained: bool,
) -> (HashMap<usize, usize>, HashMap<usize, usize>, f64, f64) {
    let mut order = Vec::with_capacity(1 + active_indices.len());
    order.push(0usize);
    for &idx in active_indices {
        if idx != 0 {
            order.push(idx);
        }
    }
    let m = order.len();

    let mut log_p_arc = vec![0.0f64; m * m];
    let mut row_buf = vec![0.0f64; m];
    for r in 0..m {
        let oi = order[r];
        for c in 0..m {
            row_buf[c] = arc_logits[oi * seq_len + order[c]] as f64;
        }
        log_softmax_slice(&row_buf, &mut log_p_arc[r * m..(r + 1) * m]);
    }

    let mut tree_sub = chu_liu_edmonds(&log_p_arc, m);

    let mut log_p_rel = vec![0.0f64; m * m * n_rels];
    let mut rel_buf = vec![0.0f64; n_rels];
    for r in 0..m {
        let oi = order[r];
        for c in 0..m {
            let oj = order[c];
            let src_base = (oi * seq_len + oj) * n_rels;
            for k in 0..n_rels {
                rel_buf[k] = rel_logits[src_base + k] as f64;
            }
            let dst_base = (r * m + c) * n_rels;
            log_softmax_slice(&rel_buf, &mut log_p_rel[dst_base..dst_base + n_rels]);
        }
    }

    let mut rel_sub = vec![0usize; m];
    for k in 1..m {
        let p = tree_sub[k] as usize;
        let base = (k * m + p) * n_rels;
        let mut best_r = 0usize;
        let mut best_v = log_p_rel[base];
        for r in 1..n_rels {
            if log_p_rel[base + r] > best_v {
                best_v = log_p_rel[base + r];
                best_r = r;
            }
        }
        rel_sub[k] = best_r;
    }

    if constrained && m > 2 {
        let is_ancestor = |tree: &[isize], u: usize, v: usize| -> bool {
            let mut cur = v as isize;
            let mut steps = 0usize;
            while cur > 0 && steps < m {
                if cur as usize == u {
                    return true;
                }
                cur = tree[cur as usize];
                steps += 1;
            }
            false
        };

        for _ in 0..3 {
            let mut slots_used: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
            for k in 1..m {
                let p = tree_sub[k] as usize;
                let r = rel_sub[k];
                if r == REL_EXTEND {
                    continue;
                }
                slots_used.entry((p, r)).or_default().push(k);
            }

            let keys: Vec<(usize, usize)> = slots_used.keys().copied().collect();
            let mut moved_any = false;
            for (p, r) in keys {
                let Some(mut kids) = slots_used.get(&(p, r)).cloned() else {
                    continue;
                };
                if kids.len() <= 1 {
                    continue;
                }
                kids.sort_by(|&a, &b| {
                    let sa = log_p_arc[a * m + p] + log_p_rel[(a * m + p) * n_rels + r];
                    let sb = log_p_arc[b * m + p] + log_p_rel[(b * m + p) * n_rels + r];
                    sb.total_cmp(&sa)
                });
                for &loser in &kids[1..] {
                    let mut cands: Vec<(f64, usize, usize)> = Vec::with_capacity(m * n_rels);
                    for cp in 0..m {
                        let a_score = log_p_arc[loser * m + cp];
                        let r_base = (loser * m + cp) * n_rels;
                        for cr in 0..n_rels {
                            cands.push((a_score + log_p_rel[r_base + cr], cp, cr));
                        }
                    }
                    cands.sort_by(|a, b| b.0.total_cmp(&a.0));
                    for &(_, cand_p, cand_r) in cands.iter().take(40) {
                        if cand_p == loser {
                            continue;
                        }
                        if cand_p == 0 && cand_r != REL_ROOT {
                            continue;
                        }
                        if cand_p != 0 && cand_r == REL_ROOT {
                            continue;
                        }
                        if (cand_r == REL_CELLR || cand_r == REL_CELLD)
                            && log_p_rel[(loser * m + cand_p) * n_rels + cand_r].exp() < 0.30
                        {
                            continue;
                        }
                        if cand_r != REL_EXTEND && slots_used.contains_key(&(cand_p, cand_r)) {
                            continue;
                        }
                        if is_ancestor(&tree_sub, loser, cand_p) {
                            continue;
                        }
                        tree_sub[loser] = cand_p as isize;
                        rel_sub[loser] = cand_r;
                        slots_used.entry((cand_p, cand_r)).or_default().push(loser);
                        moved_any = true;
                        break;
                    }
                }
            }
            if !moved_any {
                break;
            }
        }
    }

    let mut parents = HashMap::with_capacity(m);
    let mut rels = HashMap::with_capacity(m);
    let mut min_p = f64::INFINITY;
    let mut sum_p = 0.0f64;
    let mut count = 0usize;

    for k in 1..m {
        let child_orig = order[k];
        let p_sub = tree_sub[k] as usize;
        let parent_orig = order[p_sub];
        let r_id = rel_sub[k];
        parents.insert(child_orig, parent_orig);
        rels.insert(child_orig, r_id);
        let prob = (log_p_arc[k * m + p_sub] + log_p_rel[(k * m + p_sub) * n_rels + r_id]).exp();
        if prob < min_p {
            min_p = prob;
        }
        sum_p += prob;
        count += 1;
    }

    if count == 0 {
        return (parents, rels, 0.0, 0.0);
    }
    (parents, rels, min_p, sum_p / count as f64)
}

// ---------------------------------------------------------------------------
// Deterministic tree-to-LaTeX writer
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct DecodedNode {
    pub ch: String,
    pub size: f32,
    pub bbox: [f32; 4],
    pub kind: &'static str,
    pub font_cmd: &'static str,
    pub env: &'static str,
    pub latex_sym: &'static str,
}

#[derive(Debug, Clone)]
pub struct TreeLatexDiag {
    pub visited: usize,
    pub total: usize,
    pub unvisited_count: usize,
    pub ok: bool,
    pub reason: &'static str,
}

fn node_symbol(nd: &DecodedNode) -> String {
    let sym = nd.latex_sym;
    if !sym.is_empty() && sym != "<PASSTHROUGH>" {
        return escape_math_special(sym).unwrap_or(sym).to_owned();
    }
    let mut ch = nd.ch.clone();
    if let Some(first) = ch.chars().next() {
        let cp = first as u32;
        if (0x1D400..=0x1D7FF).contains(&cp) {
            ch = ch.nfkd().collect();
        }
    }
    if let Some(mapped) = unicode_to_latex(&ch) {
        return mapped.to_owned();
    }
    if !ch.is_empty() && !is_missing_char(&ch) {
        if ch == "{" || ch == "}" {
            return format!("\\{ch}");
        }
        if let Some(esc) = escape_math_special(&ch) {
            return esc.to_owned();
        }
        return ch;
    }
    String::new()
}

fn should_override_text_node(nd: &DecodedNode) -> bool {
    if nd.kind != "text" {
        return false;
    }
    let sym = nd.latex_sym;
    if sym.is_empty() || sym == "<PASSTHROUGH>" {
        return false;
    }
    let ch = nd.ch.as_str();
    is_missing_char(ch)
        || (sym != ch && !is_cjk_char(ch) && (!ch.is_ascii() || sym.starts_with('\\')))
}

fn wrap_font(tok: String, font_cmd: &str) -> String {
    if font_cmd.is_empty() || tok.is_empty() {
        return tok;
    }
    format!("\\{font_cmd}{{{tok}}}")
}

fn balance_delimiters(latex: &str) -> String {
    let mut tokens: Vec<String> = latex.split_whitespace().map(str::to_owned).collect();
    let mut stack: Vec<usize> = Vec::new();
    let mut unmatched: HashSet<usize> = HashSet::new();

    for (i, t) in tokens.iter().enumerate() {
        if t == "&" || t == r"\\" || t.starts_with(r"\begin{") || t.starts_with(r"\end{") {
            unmatched.extend(stack.drain(..));
        } else if t.starts_with(r"\left")
            && !matches!(
                t.as_str(),
                r"\leftarrow" | r"\Leftarrow" | r"\leftrightarrow" | r"\Leftrightarrow"
            )
        {
            stack.push(i);
        } else if t.starts_with(r"\right")
            && !matches!(t.as_str(), r"\rightarrow" | r"\Rightarrow")
        {
            if stack.pop().is_none() {
                unmatched.insert(i);
            }
        }
    }
    unmatched.extend(stack);
    if unmatched.is_empty() {
        return latex.to_owned();
    }
    for i in unmatched {
        let t = &tokens[i];
        if let Some(d) = t.strip_prefix(r"\left") {
            tokens[i] = if d == "." { String::new() } else { d.to_owned() };
        } else if let Some(d) = t.strip_prefix(r"\right") {
            tokens[i] = if d == "." { String::new() } else { d.to_owned() };
        }
    }
    tokens
        .into_iter()
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

static ASCII_RUN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"((?:\\(?:mathrm|text)\{[A-Za-z0-9]+\})(?:\s+\\(?:mathrm|text)\{[A-Za-z0-9]+\})+)").unwrap()
});
static ASCII_PIECE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\\(?:mathrm|text)\{([A-Za-z0-9]+)\}").unwrap());
static FONT_RUN_RES: LazyLock<Vec<(&'static str, Regex, Regex)>> = LazyLock::new(|| {
    ["mathrm", "mathbf", "mathsf", "mathtt", "mathit"]
        .into_iter()
        .map(|cmd| {
            (
                cmd,
                Regex::new(&format!(
                    r"(\\{cmd}\{{[A-Za-z0-9]+\}}(?:\s+\\{cmd}\{{[A-Za-z0-9]+\}})+)"
                ))
                .unwrap(),
                Regex::new(&format!(r"\\{cmd}\{{([A-Za-z0-9]+)\}}")).unwrap(),
            )
        })
        .collect()
});
static NAMED_OP_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"\\(?:mathrm|text)\{(arcsin|arccos|arctan|limsup|liminf|sinh|cosh|tanh|sin|cos|tan|cot|sec|csc|log|exp|lim|sup|inf|max|min|arg|det|dim|ker|gcd|ln|Pr)\}",
    )
    .unwrap()
});

fn cleanup_latex(latex: &str) -> String {
    let mut s = ASCII_RUN_RE
        .replace_all(latex, |caps: &Captures<'_>| {
            let mut inner = String::new();
            for c in ASCII_PIECE_RE.captures_iter(&caps[1]) {
                inner.push_str(&c[1]);
            }
            if is_named_op(&inner) {
                format!("\\{inner}")
            } else {
                format!("\\mathrm{{{inner}}}")
            }
        })
        .into_owned();

    for (cmd, run_re, piece_re) in FONT_RUN_RES.iter() {
        s = run_re
            .replace_all(&s, |caps: &Captures<'_>| {
                let mut inner = String::new();
                for c in piece_re.captures_iter(&caps[1]) {
                    inner.push_str(&c[1]);
                }
                if *cmd == "mathrm" && is_named_op(&inner) {
                    format!("\\{inner}")
                } else {
                    format!("\\{cmd}{{{inner}}}")
                }
            })
            .into_owned();
    }

    s = NAMED_OP_RE
        .replace_all(&s, |caps: &Captures<'_>| format!("\\{}", &caps[1]))
        .into_owned();
    s.replace(r"\text{-}", "-")
}

pub fn tree_to_latex(
    nodes: &[DecodedNode],
    parents: &[isize],
    relations: &[&str],
) -> (String, TreeLatexDiag) {
    let n = nodes.len();
    if n == 0 {
        return (
            String::new(),
            TreeLatexDiag {
                visited: 0,
                total: 0,
                unvisited_count: 0,
                ok: false,
                reason: "empty",
            },
        );
    }

    let mut children: Vec<HashMap<&str, Vec<usize>>> = vec![HashMap::new(); n];
    let mut roots: Vec<usize> = Vec::new();
    for i in 0..n {
        let p = parents[i];
        let r = relations[i];
        if p < 0 || r == "root" {
            roots.push(i);
        } else {
            children[p as usize].entry(r).or_default().push(i);
        }
    }

    let by_bbox = |a: &usize, b: &usize| {
        nodes[*a].bbox[0]
            .total_cmp(&nodes[*b].bbox[0])
            .then(nodes[*a].bbox[1].total_cmp(&nodes[*b].bbox[1]))
    };
    for cmap in &mut children {
        for list in cmap.values_mut() {
            list.sort_by(by_bbox);
        }
    }
    roots.sort_by(by_bbox);

    struct Writer<'a> {
        nodes: &'a [DecodedNode],
        parents: &'a [isize],
        relations: &'a [&'a str],
        roots_len: usize,
        children: Vec<HashMap<&'a str, Vec<usize>>>,
        visited: HashSet<usize>,
    }

    impl<'a> Writer<'a> {
        fn child(&self, idx: usize, rel: &str) -> Option<usize> {
            self.children[idx].get(rel).and_then(|v| v.first().copied())
        }

        fn mark_extends(&mut self, idx: usize) {
            let exts = self.children[idx]
                .get("extend")
                .cloned()
                .unwrap_or_default();
            for e in exts {
                self.visited.insert(e);
                self.mark_extends(e);
            }
        }

        fn has_structural_children(&self, idx: usize) -> bool {
            const STRUCT_RELS: [&str; 10] = [
                "sub", "sup", "above", "below", "num", "den", "radicand", "accentee", "cellr",
                "celld",
            ];
            let c = &self.children[idx];
            STRUCT_RELS
                .iter()
                .any(|&k| c.get(k).is_some_and(|v| !v.is_empty()))
        }

        fn attach_scripts(&mut self, idx: usize, base: String) -> String {
            let sub_node = self.child(idx, "sub").or_else(|| self.child(idx, "below"));
            let sup_node = self.child(idx, "sup").or_else(|| self.child(idx, "above"));
            let has_below_or_above =
                self.child(idx, "below").is_some() || self.child(idx, "above").is_some();
            let use_limits = has_below_or_above && self.nodes[idx].kind == "op";
            let mut out = base;
            if sup_node.is_some() && out.ends_with(r"^{\circ}") {
                out = format!("{{{out}}}");
            }
            if use_limits {
                out.push_str(r"\limits");
            }
            if let Some(sn) = sub_node {
                let sub_s = self.emit_chain(sn);
                if !sub_s.is_empty() {
                    out.push_str(&format!("_{{{sub_s}}}"));
                }
            }
            if let Some(sn) = sup_node {
                let sup_s = self.emit_chain(sn);
                if !sup_s.is_empty() {
                    out.push_str(&format!("^{{{sup_s}}}"));
                }
            }
            out
        }

        fn emit_chain(&mut self, start_idx: usize) -> String {
            let mut parts: Vec<String> = Vec::new();
            let mut cur = Some(start_idx);
            while let Some(idx) = cur {
                if self.visited.contains(&idx) {
                    break;
                }
                let kind = self.nodes[idx].kind;
                if (kind == "text" || kind == "cjk")
                    && !self.has_structural_children(idx)
                    && !should_override_text_node(&self.nodes[idx])
                {
                    let mut run_chars = String::new();
                    let mut last_node = idx;
                    let mut prev_box: Option<[f32; 4]> = None;
                    let mut nxt = Some(idx);
                    while let Some(ni) = nxt {
                        if self.visited.contains(&ni) {
                            break;
                        }
                        let n_kind = self.nodes[ni].kind;
                        if (n_kind != "text" && n_kind != "cjk")
                            || should_override_text_node(&self.nodes[ni])
                        {
                            break;
                        }
                        if ni != idx && self.has_structural_children(ni) {
                            break;
                        }
                        self.visited.insert(ni);
                        self.mark_extends(ni);
                        let ch = &self.nodes[ni].ch;
                        if !is_missing_char(ch) {
                            let nb = self.nodes[ni].bbox;
                            if let Some(pb) = prev_box {
                                let gap = nb[0] - pb[2];
                                let em_est = self.nodes[ni].size.max(4.0);
                                if gap > 0.22 * em_est {
                                    run_chars.push(' ');
                                }
                            }
                            run_chars.push_str(&escape_text_char(ch));
                            prev_box = Some(nb);
                        }
                        last_node = ni;
                        nxt = self.child(ni, "right");
                    }
                    let seg = if run_chars.is_empty() {
                        String::new()
                    } else {
                        format!("\\text{{{run_chars}}}")
                    };
                    let seg = self.attach_scripts(last_node, seg);
                    if !seg.is_empty() {
                        parts.push(seg);
                    }
                    cur = nxt;
                    continue;
                }

                self.visited.insert(idx);
                self.mark_extends(idx);
                let seg = self.emit_single(idx, false);
                if !seg.is_empty() {
                    parts.push(seg);
                }
                cur = self.child(idx, "right").or_else(|| self.child(idx, "after"));
            }
            parts.join(" ")
        }

        fn emit_grid(&mut self, head_idx: usize) -> String {
            let env = if self.nodes[head_idx].env.is_empty() {
                "aligned"
            } else {
                self.nodes[head_idx].env
            };
            let mut rows: Vec<Vec<String>> = Vec::new();
            let mut row_head = Some(head_idx);
            while let Some(rh) = row_head {
                let mut row_cells: Vec<String> = Vec::new();
                let mut cell = Some(rh);
                while let Some(ci) = cell {
                    self.visited.insert(ci);
                    self.mark_extends(ci);
                    let mut cell_seg = self.emit_single(ci, true);
                    if let Some(r_idx) = self.child(ci, "right") {
                        let tail = self.emit_chain(r_idx);
                        cell_seg = format!("{cell_seg} {tail}").trim().to_owned();
                    }
                    row_cells.push(cell_seg);
                    cell = self
                        .child(ci, "cellr")
                        .filter(|next| !self.visited.contains(next));
                }
                rows.push(row_cells);
                row_head = self
                    .child(rh, "celld")
                    .filter(|next| !self.visited.contains(next));
            }

            if (env == "aligned" || env == "gathered") && rows.len() == 1 {
                return rows[0]
                    .iter()
                    .filter(|c| !c.is_empty())
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" ");
            }

            let body = rows
                .iter()
                .map(|r| r.join(" & "))
                .collect::<Vec<_>>()
                .join(r" \\ ");
            if env == "substack" {
                return format!("\\substack{{{body}}}");
            }
            if env == "array" {
                let n_cols = rows.iter().map(Vec::len).max().unwrap_or(1).max(1);
                let spec = "c".repeat(n_cols);
                return format!("\\begin{{array}}{{{spec}}} {body} \\end{{array}}");
            }
            format!("\\begin{{{env}}} {body} \\end{{{env}}}")
        }

        fn emit_single(&mut self, idx: usize, ignore_grid: bool) -> String {
            let kind = self.nodes[idx].kind;
            if !ignore_grid
                && (self.child(idx, "cellr").is_some() || self.child(idx, "celld").is_some())
            {
                return self.emit_grid(idx);
            }

            match kind {
                "bar" => {
                    let num_s = self
                        .child(idx, "num")
                        .map(|i| self.emit_chain(i))
                        .unwrap_or_default();
                    let den_s = self
                        .child(idx, "den")
                        .map(|i| self.emit_chain(i))
                        .unwrap_or_default();
                    self.attach_scripts(idx, format!("\\frac{{{num_s}}}{{{den_s}}}"))
                }
                "atop" => {
                    let num_s = self
                        .child(idx, "num")
                        .map(|i| self.emit_chain(i))
                        .unwrap_or_default();
                    let den_s = self
                        .child(idx, "den")
                        .map(|i| self.emit_chain(i))
                        .unwrap_or_default();
                    let lf = self
                        .child(idx, "lfence")
                        .map(|i| node_symbol(&self.nodes[i]))
                        .unwrap_or_default();
                    let rf = self
                        .child(idx, "rfence")
                        .map(|i| node_symbol(&self.nodes[i]))
                        .unwrap_or_default();
                    for k in ["lfence", "rfence"] {
                        let list = self.children[idx].get(k).cloned().unwrap_or_default();
                        for fn_idx in list {
                            self.visited.insert(fn_idx);
                            self.mark_extends(fn_idx);
                        }
                    }
                    let base = if lf == "(" && rf == ")" {
                        format!("\\binom{{{num_s}}}{{{den_s}}}")
                    } else {
                        format!("\\genfrac{{{lf}}}{{{rf}}}{{0pt}}{{}}{{{num_s}}}{{{den_s}}}")
                    };
                    self.attach_scripts(idx, base)
                }
                "rad" => {
                    let rad_s = self
                        .child(idx, "radicand")
                        .map(|i| self.emit_chain(i))
                        .unwrap_or_default();
                    let base = if let Some(deg_i) = self.child(idx, "index") {
                        let deg_s = self.emit_chain(deg_i);
                        format!("\\sqrt[{deg_s}]{{{rad_s}}}")
                    } else {
                        format!("\\sqrt{{{rad_s}}}")
                    };
                    self.attach_scripts(idx, base)
                }
                "over" => {
                    let base_s = self
                        .child(idx, "overbase")
                        .map(|i| self.emit_chain(i))
                        .unwrap_or_default();
                    self.attach_scripts(idx, format!("\\overline{{{base_s}}}"))
                }
                "under" => {
                    let base_s = self
                        .child(idx, "underbase")
                        .map(|i| self.emit_chain(i))
                        .unwrap_or_default();
                    self.attach_scripts(idx, format!("\\underline{{{base_s}}}"))
                }
                "brace_over" => {
                    let base_s = self
                        .child(idx, "overbase")
                        .map(|i| self.emit_chain(i))
                        .unwrap_or_default();
                    self.attach_scripts(idx, format!("\\overbrace{{{base_s}}}"))
                }
                "brace_under" => {
                    let base_s = self
                        .child(idx, "underbase")
                        .map(|i| self.emit_chain(i))
                        .unwrap_or_default();
                    self.attach_scripts(idx, format!("\\underbrace{{{base_s}}}"))
                }
                "accent" | "botaccent" => {
                    let raw_cmd = self.nodes[idx].latex_sym;
                    let cmd = if raw_cmd.is_empty()
                        || raw_cmd == "<PASSTHROUGH>"
                        || !raw_cmd.starts_with('\\')
                    {
                        accent_cmd(raw_cmd)
                            .or_else(|| accent_cmd(&self.nodes[idx].ch))
                            .unwrap_or(r"\hat")
                    } else {
                        raw_cmd
                    };
                    let base_s = self
                        .child(idx, "accentee")
                        .map(|i| self.emit_chain(i))
                        .unwrap_or_default();
                    if base_s.is_empty() {
                        return self.attach_scripts(idx, String::new());
                    }
                    self.attach_scripts(idx, format!("{cmd}{{{base_s}}}"))
                }
                "fence_l" | "fence_m" | "fence_r" => {
                    let mut sym = node_symbol(&self.nodes[idx]);
                    if sym.is_empty() {
                        sym = ".".into();
                    }
                    if !is_valid_delimiter(&sym) {
                        let plain = if sym == "." { String::new() } else { sym };
                        return self.attach_scripts(idx, plain);
                    }
                    let base = match kind {
                        "fence_l" => format!("\\left{sym}"),
                        "fence_m" => format!("\\middle{sym}"),
                        _ => format!("\\right{sym}"),
                    };
                    self.attach_scripts(idx, base)
                }
                "empty" => {
                    let is_standalone = (self.parents[idx] < 0 && self.roots_len == 1)
                        || matches!(self.relations[idx], "sub" | "sup" | "below" | "above");
                    if is_standalone
                        && self.child(idx, "right").is_none()
                        && self.child(idx, "after").is_none()
                    {
                        let sub_node = self.child(idx, "sub").or_else(|| self.child(idx, "below"));
                        let sup_node = self.child(idx, "sup").or_else(|| self.child(idx, "above"));
                        if sub_node.is_some() != sup_node.is_some() {
                            return self.emit_chain(sub_node.or(sup_node).unwrap());
                        }
                    }
                    self.attach_scripts(idx, "{}".into())
                }
                "text" | "cjk" => {
                    if should_override_text_node(&self.nodes[idx]) {
                        let tok = node_symbol(&self.nodes[idx]);
                        return self.attach_scripts(idx, tok);
                    }
                    let ch = &self.nodes[idx].ch;
                    let seg = if !ch.is_empty() && !is_missing_char(ch) {
                        format!("\\text{{{}}}", escape_text_char(ch))
                    } else {
                        String::new()
                    };
                    self.attach_scripts(idx, seg)
                }
                _ => {
                    let mut tok = node_symbol(&self.nodes[idx]);
                    if is_unary_math_cmd(&tok) {
                        let arg = if tok == r"\sqrt" {
                            self.child(idx, "radicand")
                                .map(|i| self.emit_chain(i))
                                .unwrap_or_default()
                        } else {
                            self.child(idx, "accentee")
                                .map(|i| self.emit_chain(i))
                                .unwrap_or_default()
                        };
                        tok = if arg.is_empty() {
                            String::new()
                        } else {
                            format!("{tok}{{{arg}}}")
                        };
                    }
                    tok = wrap_font(tok, self.nodes[idx].font_cmd);
                    self.attach_scripts(idx, tok)
                }
            }
        }
    }

    let mut writer = Writer {
        nodes,
        parents,
        relations,
        roots_len: roots.len(),
        children,
        visited: HashSet::new(),
    };

    let mut out_parts = Vec::new();
    for r in roots {
        if !writer.visited.contains(&r) {
            let seg = writer.emit_chain(r);
            if !seg.is_empty() {
                out_parts.push(seg);
            }
        }
    }
    let latex = out_parts.join(" ");
    let latex = latex.trim();
    let latex = balance_delimiters(latex);
    let latex = cleanup_latex(&latex);

    let visited_count = writer.visited.len();
    let unvisited_count = n.saturating_sub(visited_count);
    let ok = unvisited_count == 0 && !latex.is_empty();
    let reason = if ok {
        "ok"
    } else if unvisited_count > 0 {
        "unvisited_nodes"
    } else {
        "empty"
    };

    (
        latex,
        TreeLatexDiag {
            visited: visited_count,
            total: n,
            unvisited_count,
            ok,
            reason,
        },
    )
}

fn argmax_last(values: &[f32], stride: usize, index: usize) -> usize {
    let base = index * stride;
    let mut best_k = 0usize;
    let mut best_v = values[base];
    for k in 1..stride {
        if values[base + k] > best_v {
            best_v = values[base + k];
            best_k = k;
        }
    }
    best_k
}

fn majority(logits: &[f32], stride: usize, pos: usize, best: usize) -> bool {
    let row = &logits[pos * stride..(pos + 1) * stride];
    let peak = f64::from(row[best]);
    row.iter().map(|&x| (f64::from(x) - peak).exp()).sum::<f64>() <= 2.0
}

fn literal_kind_majority(row: &[f32], best: usize, ch: &str, sym: &str) -> bool {
    if best > 1 || row.len() < 2 || ch.len() != 1
        || !(ch.as_bytes()[0].is_ascii_alphanumeric() || ",.;:".contains(ch))
        || !(sym == ch || sym == "<PASSTHROUGH>")
    {
        return false;
    }
    // KINDS[0..2] are char and text. Only pool these for the same literal.
    let weight = |x: &f32| (f64::from(*x) - f64::from(row[best])).exp();
    row[2..].iter().all(|&x| x < row[0].min(row[1]))
        && 2.0 * (weight(&row[0]) + weight(&row[1])) >= row.iter().map(weight).sum::<f64>()
}

fn glyph_conflict(ch: &str, sym: &str, font: &str) -> bool {
    let face = font.rsplit('+').next().unwrap_or(font).to_ascii_uppercase();
    if ch.len() == 1 && ch.as_bytes()[0].is_ascii_alphabetic()
        && matches!(sym, "+" | "-" | "=")
        && face.starts_with("ADVPS")
    {
        return false;
    }
    if ch == "∫" {
        return !matches!(sym, "<PASSTHROUGH>" | r"\int" | r"\iint" | r"\iiint");
    }
    if matches!(ch, "∑" | "∏" | "ℏ" | "∇" | "∪" | "∩" | "⇒" | "⇔") && sym != "<PASSTHROUGH>" {
        return Some(sym) != unicode_to_latex(ch);
    }
    if matches!(ch, "≳" | "≲" | "⩽" | "⩾") && matches!(sym, "&" | "<" | ">" | "=") {
        return true;
    }
    if sym.len() == 1 && (sym.as_bytes()[0].is_ascii_alphabetic() || matches!(sym, "<" | ">"))
        && face.starts_with("MSAM")
    {
        return true;
    }
    if !sym.is_empty() && sym.bytes().all(|b| b.is_ascii_digit()) {
        if matches!(ch, "⩽" | "⩾" | "≤" | "≥" | "≠" | "\u{0338}" | "∇" | "±" | "×" | "÷")
            || ["CMSY", "MSAM", "MSBM"].iter().any(|name| face.starts_with(name))
        {
            return true;
        }
    }
    ch.len() == 1
        && sym.len() == 1
        && ch != sym
        && (ch.as_bytes()[0].is_ascii_alphanumeric() || "+-=()[]<>".contains(ch))
        && (sym.as_bytes()[0].is_ascii_alphanumeric() || "+-=()[]<>.,".contains(sym))
}

// Keep the same rejection policy in Python, native Rust and browser inference.
static OUTPUT_TOKEN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"\\(?:(?:left|right)\s*(?:[.|/<>]|\\(?:\||[lr]?[vV]ert|[lr](?:angle|floor|ceil)|backslash|uparrow|downarrow))",
        r"|[a-zA-Z]+|.)|[\[\](),_^]"
    )).unwrap()
});

// Verify the serialized formula as well as the decoded tree: a visited
// node (e.g. a stacked derivative mark) can still disappear in the writer.
fn output_risk(latex: &str, nodes: &[DecodedNode], parents: &[isize], relations: &[&str], allow_fallback: bool) -> Option<&'static str> {
    static TRUNCATED_SCRIPT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[_^]\{\s*\[[^\[\]{}]*\}").unwrap());
    static SPLIT_NEGATION: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"/\s*\\in(?:[^a-zA-Z]|$)").unwrap());
    static SPLIT_FUNCTION: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?:^| )a \\(?:sin|cos|tan) (?:\\left)?\(").unwrap()
    });
    let mut unmatched = false;
    let mut delimiters = Vec::new();
    let mut stack: Vec<(&str, bool)> = Vec::new();
    let mut counts = HashMap::<&str, i32>::new();
    for m in OUTPUT_TOKEN.find_iter(latex) {
        let raw = m.as_str();
        let sided = (raw.starts_with(r"\left") || raw.starts_with(r"\right"))
            && (raw.ends_with(['.', '|', '/', '<', '>']) || raw.as_bytes()[1..].contains(&b'\\'));
        let token = match raw {
            r"\widehat" => r"\hat",
            r"\widetilde" => r"\tilde",
            s if sided && (s.ends_with('|') || s.ends_with("vert") || s.ends_with("Vert")) => {
                if s.starts_with(r"\left") { r"\left|" } else { r"\right|" }
            }
            s => s,
        };
        if sided || matches!(token, "(" | ")" | "[" | "]" | r"\{" | r"\}") {
            delimiters.push(token.trim_start_matches('\\'));
        }
        match token {
            _ if matches!(token, "(" | "[" | r"\{") || (sided && token.starts_with(r"\left")) => stack.push((token, false)),
            "," => {
                if let Some(top) = stack.last_mut() {
                    top.1 = true;
                }
            }
            _ if matches!(token, ")" | "]" | r"\}") || (sided && token.starts_with(r"\right")) => {
                let Some((open, comma)) = stack.pop() else {
                    unmatched = true;
                    continue;
                };
                let a = open.strip_prefix(r"\left").unwrap_or(open).trim_start();
                let b = token.strip_prefix(r"\right").unwrap_or(token).trim_start();
                if a != "." && b != "."
                    && !matches!((a, b), ("(", ")") | ("[", "]") | (r"\{", r"\}")
                        | (r"\langle" | "|", r"\rangle" | "|") | (r"\lfloor", r"\rfloor")
                        | (r"\lceil", r"\rceil") | ("<", ">") | ("/", "/") | (r"\backslash", r"\backslash"))
                    && !(comma && matches!(open, "(" | "[") && matches!(token, ")" | "]"))
                {
                    return Some("unbalanced_delimiter");
                }
            }
            _ => {}
        }
        *counts.entry(token).or_default() += 1;
    }
    let mut integrals = 0;
    for ((node, &parent), &rel) in nodes.iter().zip(parents).zip(relations) {
        if rel == "extend" {
            continue;
        }
        let expected = match node.ch.as_str() {
            "∫" | "∬" | "∭" => {
                integrals += match node.ch.as_str() { "∫" => 1, "∬" => 2, _ => 3 };
                None
            }
            "∮" | "∑" | "∏" | "ℏ" | "∇" | "∪" | "∩" | "⇒" | "⇔" | "≠" | "±" | "×" | "÷" => unicode_to_latex(&node.ch),
            "˙" | "\u{0307}" | "¨" | "\u{0308}" | "ˆ" | "\u{0302}" | "˜" | "\u{0303}" => accent_cmd(&node.ch),
            _ => match node.kind {
                "under" => Some(r"\underline"),
                "over" => Some(r"\overline"),
                "rad" => Some(r"\sqrt"),
                "brace_over" => Some(r"\overbrace"),
                "brace_under" => Some(r"\underbrace"),
                _ => None,
            },
        };
        if let Some(cmd) = expected {
            let count = counts.entry(cmd).or_default();
            *count -= 1;
            if *count < 0 {
                return Some("missing_symbol");
            }
        }
        // Standalone scripts on an empty virtual base are intentionally unwrapped.
        if matches!(rel, "sup" | "sub") && parent >= 0 && nodes[parent as usize].kind != "empty" {
            let count = counts.entry(if rel == "sup" { "^" } else { "_" }).or_default();
            *count -= 1;
            if *count < 0 {
                return Some("missing_script");
            }
        }
    }
    let count = |cmd: &str| counts.get(cmd).copied().unwrap_or(0);
    if integrals > 0 && integrals != count(r"\int") + 2 * count(r"\iint") + 3 * count(r"\iiint") {
        return Some("missing_symbol");
    }
    if allow_fallback && (unmatched || !stack.is_empty()) {
        // Line-wrapped fragments can have exactly the same partial fences in the PDF.
        let source = nodes.iter().map(|n| n.ch.as_str())
            .filter(|s| matches!(*s, "(" | ")" | "[" | "]" | "{" | "}"));
        if delimiters.is_empty() || !source.eq(delimiters) || TRUNCATED_SCRIPT.is_match(latex) {
            return Some("unbalanced_delimiter");
        }
    }
    if allow_fallback && SPLIT_NEGATION.is_match(latex) {
        return Some("ambiguous_negation");
    }
    if allow_fallback && SPLIT_FUNCTION.is_match(latex) {
        return Some("ambiguous_function");
    }
    None
}

fn ragged_matrix(nodes: &[DecodedNode], parents: &[isize], relations: &[&str]) -> bool {
    let mut right = vec![None; nodes.len()];
    let mut down = vec![None; nodes.len()];
    for (i, (&parent, &rel)) in parents.iter().zip(relations).enumerate() {
        if parent >= 0 {
            match rel {
                "cellr" => right[parent as usize] = Some(i),
                "celld" => down[parent as usize] = Some(i),
                _ => {}
            }
        }
    }
    for (i, node) in nodes.iter().enumerate() {
        if node.env.ends_with("matrix") || node.env == "array" {
            let mut width = None;
            let mut row = Some(i);
            while let Some(head) = row {
                let cols = std::iter::successors(Some(head), |&col| right[col]).count();
                if width.replace(cols).is_some_and(|w| w != cols) {
                    return true;
                }
                row = down[head];
            }
        }
    }
    false
}

fn structure_risk(
    nodes: &[DecodedNode],
    parents: &[isize],
    relations: &[&str],
    real: usize,
    allow_fallback: bool,
) -> Option<&'static str> {
    if relations.contains(&"celld") {
        if allow_fallback && !relations.contains(&"cellr") && nodes.iter().all(|n| matches!(n.env, "" | "aligned" | "gathered")) {
            return Some("ambiguous_stack");
        }
        if allow_fallback && nodes.iter().any(|n| n.kind == "cjk" || is_protected_cjk(&n.ch)) {
            return Some("mixed_text_grid");
        }
        if ragged_matrix(nodes, parents, relations) {
            return Some("ragged_matrix");
        }
    }
    let mut required = vec![0u8; nodes.len()];
    for (child, &parent) in parents.iter().enumerate() {
        if parent < 0 {
            continue;
        }
        let p = parent as usize;
        match relations[child] {
            "num" => required[p] |= 1,
            "den" => required[p] |= 2,
            "radicand" => required[p] |= 4,
            "overbase" => required[p] |= 8,
            "underbase" => required[p] |= 16,
            "accentee" => required[p] |= 32,
            "sup" | "sub" if p < real && child < real => {
                let (base, script) = (&nodes[p], &nodes[child]);
                if matches!(base.kind, "char" | "text") && matches!(script.kind, "char" | "text") {
                    if matches!(node_symbol(base).as_str(), "+" | "-" | "=") {
                        return Some("operator_script");
                    }
                    if (relations[child] == "sup" && script.bbox[1] >= base.bbox[3])
                        || (relations[child] == "sub" && script.bbox[3] <= base.bbox[1])
                    {
                        return Some("script_geometry");
                    }
                }
            }
            _ => {}
        }
    }
    for ((node, bits), &rel) in nodes.iter().zip(required).zip(relations) {
        if rel == "extend" {
            continue;
        }
        match node.kind {
            "bar" | "atop" if bits & 3 != 3 => return Some("incomplete_fraction"),
            "rad" if bits & 4 == 0 => return Some("incomplete_radical"),
            "over" | "brace_over" if bits & 8 == 0 => return Some("incomplete_accent"),
            "under" | "brace_under" if bits & 16 == 0 => return Some("incomplete_accent"),
            "accent" | "botaccent" if bits & 32 == 0 => return Some("incomplete_accent"),
            _ => {}
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub fn decode_pdf_formula_logits(
    nodes: &[PdfFormulaNode],
    n_slots: usize,
    seq_len: usize,
    arc_l: &[f32],
    rel_l: &[f32],
    n_rels: usize,
    kind_l: &[f32],
    n_kinds: usize,
    fcmd_l: &[f32],
    n_fcmds: usize,
    env_l: &[f32],
    n_envs: usize,
    sym_l: &[f32],
    n_syms: usize,
    slot_l: &[f32],
    n_slot_cls: usize,
    min_conf: f64,
) -> PdfFormulaPrediction {
    decode_pdf_formula_with_policy(
        nodes, n_slots, seq_len, arc_l, rel_l, n_rels, kind_l, n_kinds, fcmd_l, n_fcmds,
        env_l, n_envs, sym_l, n_syms, slot_l, n_slot_cls, min_conf, true,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn decode_pdf_formula_with_policy(
    nodes: &[PdfFormulaNode], n_slots: usize, seq_len: usize,
    arc_l: &[f32], rel_l: &[f32], n_rels: usize, kind_l: &[f32], n_kinds: usize,
    fcmd_l: &[f32], n_fcmds: usize, env_l: &[f32], n_envs: usize,
    sym_l: &[f32], n_syms: usize, slot_l: &[f32], n_slot_cls: usize,
    min_conf: f64, allow_fallback: bool,
) -> PdfFormulaPrediction {
    let n_nodes = nodes.len();
    let mut used_slots = Vec::new();
    for k in 0..n_slots {
        if argmax_last(slot_l, n_slot_cls, k) == 1 {
            used_slots.push(1 + k);
        }
    }

    let off = 1 + n_slots;
    let mut active = Vec::with_capacity(used_slots.len() + n_nodes);
    active.extend_from_slice(&used_slots);
    for j in 0..n_nodes {
        active.push(off + j);
    }

    let (p_map, r_map, min_p, mean_p) =
        decode_tree_with_confidence(arc_l, rel_l, seq_len, n_rels, &active, true);

    let mut pred_nodes = Vec::with_capacity(n_nodes + used_slots.len());
    let mut conflict = false;
    let mut ambiguous = false;
    let mut invalid_logits = false;
    let mut seq_to_local = HashMap::with_capacity(n_nodes + used_slots.len());
    for (j, nd) in nodes.iter().enumerate() {
        let pos = off + j;
        seq_to_local.insert(pos, j);
        let k_id = argmax_last(kind_l, n_kinds, pos).min(KINDS.len() - 1);
        let f_id = argmax_last(fcmd_l, n_fcmds, pos).min(FONT_CMDS.len() - 1);
        let e_id = argmax_last(env_l, n_envs, pos).min(ENVS.len() - 1);
        let s_id = argmax_last(sym_l, n_syms, pos).min(CANONICAL_SYMBOLS.len() - 1);
        let mut kind = KINDS[k_id];
        let mut latex_sym = CANONICAL_SYMBOLS[s_id];
        if !nd.is_rule && is_protected_cjk(&nd.ch) {
            if kind != "text" && kind != "cjk" {
                kind = "cjk";
            }
            latex_sym = "<PASSTHROUGH>";
        } else if !nd.is_rule && r_map.get(&pos).and_then(|&r| RELATIONS.get(r)) != Some(&"extend") {
            conflict |= glyph_conflict(&nd.ch, latex_sym, &nd.font);
            let kinds = &kind_l[pos * n_kinds..(pos + 1) * n_kinds];
            let syms = &sym_l[pos * n_syms..(pos + 1) * n_syms];
            invalid_logits |= kinds.iter().chain(syms).any(|x| !x.is_finite());
            ambiguous |= allow_fallback && (!majority(sym_l, n_syms, pos, s_id)
                || (!majority(kind_l, n_kinds, pos, k_id)
                    && !literal_kind_majority(kinds, k_id, &nd.ch, latex_sym)));
        }
        pred_nodes.push(DecodedNode {
            ch: nd.ch.clone(),
            size: nd.size,
            bbox: nd.bbox,
            kind,
            font_cmd: FONT_CMDS[f_id],
            env: ENVS[e_id],
            latex_sym,
        });
    }

    for (sk_idx, &spos) in used_slots.iter().enumerate() {
        seq_to_local.insert(spos, n_nodes + sk_idx);
        let k_id = argmax_last(kind_l, n_kinds, spos).min(KINDS.len() - 1);
        let e_id = argmax_last(env_l, n_envs, spos).min(ENVS.len() - 1);
        let s_id = argmax_last(sym_l, n_syms, spos).min(CANONICAL_SYMBOLS.len() - 1);
        pred_nodes.push(DecodedNode {
            ch: String::new(),
            size: 10.0,
            bbox: [0.0, 0.0, 0.0, 0.0],
            kind: KINDS[k_id],
            font_cmd: "",
            env: ENVS[e_id],
            latex_sym: CANONICAL_SYMBOLS[s_id],
        });
    }

    let mut parents = Vec::with_capacity(pred_nodes.len());
    let mut relations = Vec::with_capacity(pred_nodes.len());
    for pos in (0..n_nodes).map(|j| off + j).chain(used_slots.iter().copied()) {
        let pp = p_map.get(&pos).copied().unwrap_or(0);
        parents.push(if pp == 0 {
            -1
        } else {
            seq_to_local.get(&pp).map_or(-1, |&idx| idx as isize)
        });
        let rid = r_map.get(&pos).copied().unwrap_or(0).min(RELATIONS.len() - 1);
        relations.push(RELATIONS[rid]);
    }

    let (latex, diag) = tree_to_latex(&pred_nodes, &parents, &relations);
    let reason = if latex.trim().is_empty() {
        "empty"
    } else if !diag.ok {
        diag.reason
    } else if !min_p.is_finite() || min_p < min_conf {
        "low_conf"
    } else if let Some(reason) = structure_risk(&pred_nodes, &parents, &relations, n_nodes, allow_fallback) {
        reason
    } else if conflict {
        "glyph_conflict"
    } else if invalid_logits {
        "invalid_logits"
    } else if ambiguous {
        "ambiguous_glyph"
    } else if let Some(reason) = output_risk(&latex, &pred_nodes, &parents, &relations, allow_fallback) {
        reason
    } else {
        "ok"
    };
    let ok = reason == "ok";

    PdfFormulaPrediction {
        latex: if ok { latex } else { String::new() },
        ok,
        min_conf: min_p,
        mean_conf: mean_p,
        reason,
    }
}

// --- ORT Model integration ---

impl PdfFormulaMeta {
    pub(crate) fn from_session(session: &ort::session::Session) -> Result<Self, Error> {
        let meta = session
            .metadata()
            .map_err(|e| crate::error(ErrorCode::InvalidInput, e))?;
        let config_str = meta.custom("config_json").ok_or_else(|| {
            crate::error(
                ErrorCode::Unsupported,
                "RapidFormula-PDF 缺少 config_json 元数据",
            )
        })?;
        let vocab_str = meta.custom("vocab_json").ok_or_else(|| {
            crate::error(
                ErrorCode::Unsupported,
                "RapidFormula-PDF 缺少 vocab_json 元数据",
            )
        })?;
        Self::from_json_strings(&config_str, &vocab_str)
    }
}

impl crate::Model {
    /// Run `RapidFormula-PDF` ONNX inference on pre-extracted glyph/rule primitives and bitmaps.
    pub fn recognize_pdf_formula(
        &mut self,
        nodes: &[PdfFormulaNode],
        bmps: &[u8],
        bmp_size: usize,
        min_conf: f64,
        max_nodes: usize,
    ) -> Result<PdfFormulaPrediction, Error> {
        self.recognize_pdf_formula_with_policy(nodes, bmps, bmp_size, min_conf, max_nodes, true)
    }

    pub fn recognize_pdf_formula_with_policy(
        &mut self,
        nodes: &[PdfFormulaNode],
        bmps: &[u8],
        bmp_size: usize,
        min_conf: f64,
        max_nodes: usize,
        allow_fallback: bool,
    ) -> Result<PdfFormulaPrediction, Error> {
        use ort::{session::SessionInputValue, value::Tensor};
        let n_nodes = nodes.len();
        if n_nodes == 0 {
            return Ok(PdfFormulaPrediction {
                latex: String::new(),
                ok: false,
                min_conf: 0.0,
                mean_conf: 0.0,
                reason: "no_glyphs",
            });
        }
        if !nodes.iter().any(|nd| !nd.is_rule) {
            return Ok(PdfFormulaPrediction {
                latex: String::new(),
                ok: false,
                min_conf: 0.0,
                mean_conf: 0.0,
                reason: "rules_only",
            });
        }
        if n_nodes > max_nodes {
            return Ok(PdfFormulaPrediction {
                latex: String::new(),
                ok: false,
                min_conf: 0.0,
                mean_conf: 0.0,
                reason: "too_long",
            });
        }

        if self.pdf_formula.is_none() {
            self.pdf_formula = Some(PdfFormulaMeta::from_session(&self.session)?);
        }
        let meta = self.pdf_formula.as_ref().unwrap();
        let n_slots = meta.n_slots;
        let n_char_vocab = meta.n_char_vocab;
        let expected_bmp = meta.bmp_size;
        if bmp_size != expected_bmp {
            return Err(crate::error(
                ErrorCode::InvalidInput,
                format!("RapidFormula-PDF bmp_size mismatch: got {bmp_size}, expected {expected_bmp}"),
            ));
        }

        let feats = build_sequence_tensors(nodes, bmps, &meta.vocab, n_slots, n_char_vocab, bmp_size);
        let l = feats.seq_len;

        let t_char = Tensor::from_array((vec![1usize, l], feats.char_ids))
            .map_err(|e| crate::error(ErrorCode::InvalidInput, e))?;
        let t_node = Tensor::from_array((vec![1usize, l, 28], feats.node_feats))
            .map_err(|e| crate::error(ErrorCode::InvalidInput, e))?;
        let t_bmp = Tensor::from_array((vec![1usize, l, feats.bmp_size, feats.bmp_size], feats.glyph_bmps))
            .map_err(|e| crate::error(ErrorCode::InvalidInput, e))?;
        let t_pair = Tensor::from_array((vec![1usize, l, l, 16], feats.pair_feats))
            .map_err(|e| crate::error(ErrorCode::InvalidInput, e))?;
        let t_mask = Tensor::from_array((vec![1usize, l], feats.valid_mask))
            .map_err(|e| crate::error(ErrorCode::InvalidInput, e))?;

        let inputs: Vec<(&str, SessionInputValue<'static>)> = vec![
            ("char_ids", t_char.into()),
            ("node_feats", t_node.into()),
            ("glyph_bmps", t_bmp.into()),
            ("pair_feats", t_pair.into()),
            ("valid_mask", t_mask.into()),
        ];

        let outputs = self
            .session
            .run(inputs)
            .map_err(|e| crate::error(ErrorCode::InvalidInput, e))?;

        let extract = |name: &str| -> Result<(&[i64], &[f32]), Error> {
            let val = outputs.get(name).ok_or_else(|| {
                crate::error(
                    ErrorCode::Unsupported,
                    format!("RapidFormula-PDF missing output {name}"),
                )
            })?;
            let (shape, data) = val
                .try_extract_tensor::<f32>()
                .map_err(|e| crate::error(ErrorCode::InvalidInput, e))?;
            Ok((&shape[..], data))
        };

        let (_, arc_l) = extract("arc_logits")?;
        let (rel_shape, rel_l) = extract("rel_logits")?;
        let (kind_shape, kind_l) = extract("kind_logits")?;
        let (fcmd_shape, fcmd_l) = extract("font_cmd_logits")?;
        let (env_shape, env_l) = extract("env_logits")?;
        let (sym_shape, sym_l) = extract("sym_logits")?;
        let (slot_shape, slot_l) = extract("slot_use_logits")?;

        let n_rels = *rel_shape.last().unwrap_or(&19) as usize;
        let n_kinds = *kind_shape.last().unwrap_or(&(KINDS.len() as i64)) as usize;
        let n_fcmds = *fcmd_shape.last().unwrap_or(&(FONT_CMDS.len() as i64)) as usize;
        let n_envs = *env_shape.last().unwrap_or(&(ENVS.len() as i64)) as usize;
        let n_syms = *sym_shape.last().unwrap_or(&(CANONICAL_SYMBOLS.len() as i64)) as usize;
        let n_slot_cls = *slot_shape.last().unwrap_or(&2) as usize;

        Ok(decode_pdf_formula_with_policy(
            nodes, n_slots, l, arc_l, rel_l, n_rels, kind_l, n_kinds, fcmd_l, n_fcmds, env_l,
            n_envs, sym_l, n_syms, slot_l, n_slot_cls, min_conf, allow_fallback,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_node(ch: &str, x: f32, kind: &'static str, sym: &'static str) -> DecodedNode {
        DecodedNode {
            ch: ch.into(),
            size: 10.0,
            bbox: [x, 0.0, x + 5.0, 10.0],
            kind,
            font_cmd: "",
            env: "",
            latex_sym: sym,
        }
    }

    #[test]
    fn pdf_risk_rejects_ambiguity_and_incomplete_structures() {
        assert!(!majority(&[0.0, 0.0, 0.0], 3, 0, 0));
        assert!(majority(&[5.0, 0.0, 0.0], 3, 0, 0));
        assert!(glyph_conflict("K", "-", "CustomMath"));
        assert!(glyph_conflict("ℏ", "}", "MSBM10"));
        assert!(glyph_conflict("O", "O", "MSAM10"));
        assert!(glyph_conflict(">", ">", "MSAM10"));
        assert!(glyph_conflict("≳", "&", "txsym"));
        assert!(!glyph_conflict("K", "-", "AdvPS44A44B"));
        assert!(glyph_conflict("5", "5", "XYZ+CMSY10"));
        assert!(glyph_conflict("⩽", "6", "MSAM10"));
        assert!(!glyph_conflict("5", "5", "CMR10"));
        let nodes = [
            mk_node("√", 0., "rad", r"\sqrt"),
            mk_node("-", 1., "rad", "<PASSTHROUGH>"),
            mk_node("x", 2., "char", "x"),
        ];
        assert_eq!(structure_risk(&nodes, &[-1, 0, 0], &["root", "extend", "radicand"], 3, true), None);
        assert_eq!(
            structure_risk(&nodes[..2], &[-1, 0], &["root", "extend"], 2, true),
            Some("incomplete_radical")
        );
    }

    #[test]
    fn serialized_marks_delimiters_and_matrix_rows() {
        assert_eq!(output_risk(r"f(x) \in (0,1]", &[], &[], &[], true), None);
        assert_eq!(output_risk(r"\left\{ x \right.", &[], &[], &[], true), None);
        assert_eq!(output_risk(r"a \tan ( x )", &[], &[], &[], true), Some("ambiguous_function"));
        let standalone = [mk_node("", 0., "empty", ""), mk_node("P", 1., "char", "P")];
        assert_eq!(output_risk("P", &standalone, &[-1, 0], &["root", "sub"], true), None);
        for latex in ["x)", "[x", r"\{x)", "f(x]", r"\left\lfloor x \right]"] {
            assert_eq!(output_risk(latex, &[], &[], &[], true), Some("unbalanced_delimiter"));
        }
        let mark = [mk_node("˙", 0., "accent", "^")];
        assert_eq!(structure_risk(&mark, &[-1], &["root"], 1, true), Some("incomplete_accent"));
        assert_eq!(output_risk("W", &mark, &[-1], &["root"], true), Some("missing_symbol"));
        assert_eq!(output_risk(r"\dot{\hat{W}}", &mark, &[-1], &["root"], true), None);
        let mut cells = vec![mk_node("x", 0., "char", "x"); 4];
        cells[0].env = "bmatrix";
        assert_eq!(output_risk("x", &cells[..2], &[-1, 0], &["root", "sup"], true), Some("missing_script"));
        assert!(ragged_matrix(&cells[..3], &[-1, 0, 0], &["root", "cellr", "celld"]));
        assert!(!ragged_matrix(&cells, &[-1, 0, 0, 2], &["root", "cellr", "celld", "cellr"]));
    }

    #[test]
    fn equivalent_notation_fragments_and_fallback_policy() {
        for tex in [r"\left. \frac{df}{dx} \right|_{x=0}", r"\left| x \right.",
                    r"\left. f \right\vert", r"\left\| A \right.", r"\left\langle x \right|",
                    r"\left| x \right\rangle", r"\left. f \right\rfloor"] {
            assert_eq!(output_risk(tex, &[], &[], &[], true), None);
        }
        let pair = |a, b| [mk_node(a, 0., "char", ""), mk_node(b, 1., "char", "")];
        let check = |tex, nodes: &[DecodedNode], fallback| {
            output_risk(tex, nodes, &[-1, 0], &["root", "right"], fallback)
        };
        assert_eq!(check(r"\widehat{AB} + \widetilde{AB}", &pair("ˆ", "˜"), true), None);
        assert_eq!(check(r"\iint x", &pair("∫", "∫"), true), None);
        assert_eq!(check(r"\int x", &pair("∫", "∫"), false), Some("missing_symbol"));
        assert_eq!(check("( x", &pair("(", "x"), true), None);
        assert_eq!(check("G^{[}", &pair("G", "["), true), Some("unbalanced_delimiter"));
        assert_eq!(check("G^{[1]}", &pair("[", "]"), true), None);
        assert_eq!(check(r"y / \in B", &pair("/", "∈"), true), Some("ambiguous_negation"));
        assert_eq!(check(r"y / \int f", &pair("/", "∫"), true), None);
        assert_eq!(check(r"y / \in B", &pair("/", "∈"), false), None);
        assert_eq!(check("x )", &pair("x", "y"), true), Some("unbalanced_delimiter"));
        assert_eq!(check("x )", &pair("x", "y"), false), None);
        assert_eq!(check("(x]", &pair("(", "]"), false), Some("unbalanced_delimiter"));
        let logits = [0.48_f32.ln(), 0.47_f32.ln(), 0.05_f32.ln()];
        assert!(!majority(&logits, 3, 0, 0));
        assert!(literal_kind_majority(&logits, 0, "x", "x"));
        assert!(!literal_kind_majority(&[0.48_f32.ln(), 0.05_f32.ln(), 0.47_f32.ln()], 0, "x", "x"));
        assert!(!literal_kind_majority(&logits, 0, "+", "+"));
    }

    #[test]
    fn canonical_symbols_and_crc32_match_python() {
        assert_eq!(CANONICAL_SYMBOLS.len(), 265);
        assert_eq!(CANONICAL_SYMBOLS[0], "<PASSTHROUGH>");
        assert_eq!(CANONICAL_SYMBOLS[264], "^");
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn tree_to_latex_mathjax_safety_cases() {
        // 1. Subscript '%' escaped as '\%'
        let nodes = vec![
            mk_node("Q", 0.0, "char", "Q"),
            mk_node("%", 6.0, "char", "%"),
        ];
        let (latex, diag) = tree_to_latex(&nodes, &[-1, 0], &["root", "sub"]);
        assert!(diag.ok);
        assert_eq!(latex, r"Q_{\%}");

        // 2. Accent with non-backslash latex_sym mapped to \hat
        let nodes = vec![
            mk_node("^", 0.0, "accent", "^"),
            mk_node("A", 0.0, "char", "A"),
        ];
        let (latex, diag) = tree_to_latex(&nodes, &[-1, 0], &["root", "accentee"]);
        assert!(diag.ok);
        assert_eq!(latex, r"\hat{A}");

        // 3. Array includes column spec {cc}
        let mut n0 = mk_node("a", 0.0, "char", "a");
        n0.env = "array";
        let n1 = mk_node("b", 10.0, "char", "b");
        let (latex, diag) = tree_to_latex(&[n0, n1], &[-1, 0], &["root", "cellr"]);
        assert!(diag.ok);
        assert_eq!(latex, r"\begin{array}{cc} a & b \end{array}");

        // 4. Substack emits \substack{...}
        let mut s0 = mk_node("i", 0.0, "char", "i");
        s0.env = "substack";
        let s1 = mk_node("j", 0.0, "char", "j");
        let (latex, diag) = tree_to_latex(&[s0, s1], &[-1, 0], &["root", "celld"]);
        assert!(diag.ok);
        assert_eq!(latex, r"\substack{i \\ j}");

        // 5. Invalid fence symbol degrades cleanly instead of \left x
        let nodes = vec![mk_node("x", 0.0, "fence_l", "x")];
        let (latex, diag) = tree_to_latex(&nodes, &[-1], &["root"]);
        assert!(diag.ok);
        assert_eq!(latex, "x");

        // 6. Standalone empty root with only sup unwraps instead of {}^{x}
        let nodes = vec![
            mk_node("", 0.0, "empty", "<PASSTHROUGH>"),
            mk_node("x", 5.0, "char", "x"),
        ];
        let (latex, diag) = tree_to_latex(&nodes, &[-1, 0], &["root", "sup"]);
        assert!(diag.ok);
        assert_eq!(latex, "x");

        // 7. Per-cell delimiter balancing strips dangling \left across &
        let mut c0 = mk_node("(", 0.0, "fence_l", "(");
        c0.env = "aligned";
        let c1 = mk_node("a", 6.0, "char", "a");
        let (latex, diag) = tree_to_latex(&[c0, c1], &[-1, 0], &["root", "cellr"]);
        assert!(diag.ok);
        assert!(!latex.contains(r"\left"));

        // 8. Degree symbol followed by superscript wraps in braces
        let nodes = vec![
            mk_node("\u{00b0}", 0.0, "char", r"\degree"),
            mk_node("2", 5.0, "char", "2"),
        ];
        let (latex, diag) = tree_to_latex(&nodes, &[-1, 0], &["root", "sup"]);
        assert!(diag.ok);
        assert_eq!(latex, r"{^{\circ}}^{2}");

        // 9. Named operator & text hyphen cleanup
        let cleaned = cleanup_latex(r"\mathrm{s} \mathrm{i} \mathrm{n} \text{-} x");
        assert_eq!(cleaned, r"\sin - x");

        // 10. Garbled custom-encoded font char tagged as 'text' uses decoded canonical latex_sym
        let nodes = vec![
            mk_node("\u{00f0}", 0.0, "text", "("),
            mk_node("S", 6.0, "text", "S"),
            mk_node("\u{201c}", 12.0, "text", "<PASSTHROUGH>"),
            mk_node("中", 18.0, "text", "x"),
        ];
        let (latex, diag) = tree_to_latex(&nodes, &[-1, 0, 1, 2], &["root", "right", "right", "right"]);
        assert!(diag.ok);
        assert_eq!(latex, "( \\text{S\u{201c}中}");
    }
}
