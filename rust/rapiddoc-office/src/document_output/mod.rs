//! Native Office model -> middle contract. JSON is only a serialization boundary.
use crate::{
    docx::{
        body::{self, Content, Integer, Kind},
        spans,
    },
    Result,
};
use num_bigint::BigInt;
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};
pub mod html;
pub mod inline;
pub mod render;

#[derive(Debug, Default, Clone, Serialize)]
pub struct Span {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub style: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub children: Option<Vec<Span>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub html: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_base64: Option<Arc<str>>,
}
#[derive(Debug, Clone, Serialize)]
pub struct Line {
    pub spans: Vec<Span>,
}
#[derive(Debug, Default, Clone, Serialize)]
pub struct Block {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lines: Option<Vec<Line>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blocks: Option<Vec<Block>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anchor: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefix: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub level: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_numbered_style: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub section_number: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attribute: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ilevel: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start: Option<Integer>,
    #[serde(skip)]
    depth: i64,
}
#[derive(Debug, Serialize)]
pub struct Page {
    pub para_blocks: Vec<Block>,
    pub discarded_blocks: Vec<Block>,
    pub page_idx: usize,
}
#[derive(Debug, Serialize)]
pub struct Middle {
    pub pdf_info: Vec<Page>,
    #[serde(rename = "_backend")]
    pub backend: &'static str,
    #[serde(rename = "_version_name")]
    pub version: String,
}
pub struct Output {
    pub middle: Middle,
    pub assets: BTreeMap<String, Arc<[u8]>>,
}
impl Span {
    fn text(kind: &str, content: String) -> Self {
        Self {
            kind: kind.into(),
            content: Some(content),
            ..Self::default()
        }
    }
}
impl Block {
    fn lines(kind: &str, spans: Vec<Span>) -> Self {
        Self {
            kind: kind.into(),
            lines: Some(vec![Line { spans }]),
            ..Self::default()
        }
    }
    pub fn spans(&self) -> impl Iterator<Item = &Span> {
        self.lines.iter().flatten().flat_map(|l| &l.spans)
    }
    pub fn children(&self) -> &[Block] {
        self.blocks.as_deref().unwrap_or(&[])
    }
}
fn inline(s: Vec<spans::Span>) -> Vec<Span> {
    let mut out = vec![];
    for s in s {
        match s {
            spans::Span::Text { content, styles } => out.push(Span {
                style: styles.into_iter().map(str::to_owned).collect(),
                ..Span::text("text", content)
            }),
            spans::Span::Equation { content } => out.push(Span::text("inline_equation", content)),
            spans::Span::Link { url, content } => {
                let children = inline(content);
                if let Some(url) = crate::links::sanitize(Some(&url)) {
                    let content = children
                        .iter()
                        .filter_map(|s| s.content.as_deref())
                        .collect::<String>();
                    out.push(Span {
                        url: Some(url.into()),
                        children: Some(children),
                        ..Span::text("hyperlink", content)
                    });
                } else {
                    out.extend(children);
                }
            }
        }
    }
    out
}
fn plain(content: &Content) -> String {
    match content {
        Content::Spans(s) => s
            .iter()
            .map(|s| match s {
                spans::Span::Text { content, .. } | spans::Span::Equation { content } => {
                    content.clone()
                }
                spans::Span::Link { content, .. } => plain(&Content::Spans(content.clone())),
            })
            .collect(),
        _ => String::new(),
    }
}
fn kind(k: Kind) -> &'static str {
    match k {
        Kind::Text => "text",
        Kind::DocTitle | Kind::ParagraphTitle => "title",
        Kind::Caption => "caption",
        Kind::Code => "code",
        Kind::Textbox => "textbox",
        Kind::Equation => "interline_equation",
        Kind::List => "list",
        Kind::Index => "index",
        Kind::Table => "table",
        Kind::Header => "header",
        Kind::Footer => "footer",
        Kind::PageFootnote => "page_footnote",
        Kind::Image => "image",
        Kind::Chart => "chart",
    }
}
fn is_english_table_caption_prefix(text: &str) -> Option<(usize, bool)> {
    use regex::Regex;
    use std::sync::LazyLock;
    static PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"^(?i:table|tab\.?)(?:\s*(?P<colon>[:：])|\s+(?:\d+[A-Z]?(?:[.\-]\d+[A-Z]?)*|[IVXLCDM]+(?:[.\-]\d+[A-Z]?)*|[A-Z](?:[.\-]?\d+[A-Z]?(?:[.\-]\d+[A-Z]?)*)?))",
        )
        .unwrap()
    });
    let caps = PREFIX_RE.captures(text)?;
    let end = caps.get(0)?.end();
    let has_colon = caps.name("colon").is_some();
    if !has_colon {
        if let Some(next_ch) = text[end..].chars().next() {
            if !(next_ch.is_whitespace() || matches!(next_ch, ':' | '：' | '.' | '-' | '—')) {
                return None;
            }
        }
    }
    Some((end, has_colon))
}

fn is_table_caption_prefix(text: &str) -> bool {
    use regex::Regex;
    use std::sync::LazyLock;
    static ZH_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^表(?:\s*[\d一二三四五六七八九十百千IVXLCDM]+|\s+\S|[:：])").unwrap()
    });
    let trimmed = text.trim();
    ZH_RE.is_match(trimmed) || is_english_table_caption_prefix(trimmed).is_some()
}

fn is_likely_footnote_text(text: &str) -> bool {
    use regex::Regex;
    use std::sync::LazyLock;
    static FOOTNOTE_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"(?i)^(?:(?:注|备注|附注|说明|资料来源|数据来源|信息来源|来源|notes?|(?:data\s+)?sources?)\s*[\d一二三四五六七八九十①-⑩]?\s*[:：.、)]|[*†‡※]|\(\d+\)|（\d+）|[①-⑩]|\d+[.、)])",
        )
        .unwrap()
    });
    FOOTNOTE_RE.is_match(text.trim())
}

fn is_table_unit_line(text: &str) -> bool {
    use regex::Regex;
    use std::sync::LazyLock;
    static UNIT_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)(?:(?:金额|货币|数量)?单位|units?)\s*[:：]").unwrap());
    let trimmed = text.trim();
    let char_len = trimmed.chars().count();
    char_len > 0
        && char_len <= 40
        && !trimmed.contains('\n')
        && !trimmed.ends_with('。')
        && !is_likely_footnote_text(trimmed)
        && UNIT_RE.is_match(trimmed)
}

fn is_no_bbox_table_title_text(text: &str) -> bool {
    use regex::Regex;
    use std::sync::LazyLock;
    static MULTI_SENTENCE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"[.!?]\s+[A-Z]").unwrap());
    let trimmed = text.trim();
    if !is_table_caption_prefix(trimmed)
        || trimmed.contains('\n')
        || trimmed.ends_with(':')
        || trimmed.ends_with('：')
        || trimmed.contains('。')
    {
        return false;
    }
    let Some((end, has_colon)) = is_english_table_caption_prefix(trimmed) else {
        return true;
    };
    let mut rest = trimmed[end..].trim_start();
    if let Some(first) = rest.chars().next() {
        if matches!(first, ':' | '：' | '.' | '-' | '—') {
            rest = rest[first.len_utf8()..].trim_start();
        } else if !has_colon && first.is_ascii_lowercase() {
            return false;
        }
    }
    !MULTI_SENTENCE.is_match(rest)
}

fn is_no_bbox_table_title(kinds: &[String], source: &[body::Block], pos: usize) -> bool {
    matches!(kinds[pos].as_str(), "caption" | "table_caption")
        || (kinds[pos] == "text" && is_no_bbox_table_title_text(&plain(&source[pos].content)))
}

fn table_title_start_above(
    kinds: &[String],
    source: &[body::Block],
    table_pos: usize,
) -> Option<usize> {
    if table_pos == 0 {
        return None;
    }
    let title_pos = if is_no_bbox_table_title(kinds, source, table_pos - 1) {
        table_pos - 1
    } else if table_pos >= 2
        && kinds[table_pos - 1] == "text"
        && is_table_unit_line(&plain(&source[table_pos - 1].content))
        && is_no_bbox_table_title(kinds, source, table_pos - 2)
    {
        table_pos - 2
    } else {
        return None;
    };
    if kinds[title_pos] == "caption"
        && title_pos > 0
        && matches!(kinds[title_pos - 1].as_str(), "image" | "chart")
        && !is_no_bbox_table_title_text(&plain(&source[title_pos].content))
    {
        return None;
    }
    Some(title_pos)
}

fn has_table_title_below(kinds: &[String], source: &[body::Block], table_pos: usize) -> bool {
    table_pos + 1 < source.len() && is_no_bbox_table_title(kinds, source, table_pos + 1)
}

fn types(source: &[body::Block]) -> Vec<String> {
    let mut kinds = source
        .iter()
        .map(|b| kind(b.kind).to_owned())
        .collect::<Vec<_>>();
    let table_positions: Vec<usize> = kinds
        .iter()
        .enumerate()
        .filter_map(|(i, k)| (k == "table").then_some(i))
        .collect();
    if !table_positions.is_empty() {
        let starts: Vec<Option<usize>> = table_positions
            .iter()
            .map(|&pos| table_title_start_above(&kinds, source, pos))
            .collect();
        let mut first = 0usize;
        for (last, &table_pos) in table_positions.iter().enumerate() {
            if last + 1 < table_positions.len() && starts[last + 1] == Some(table_pos + 1) {
                continue;
            }
            let has_unit = (first..=last)
                .any(|i| starts[i].is_some_and(|s| s + 2 == table_positions[i]));
            let caption_below = starts[first].is_none()
                && !has_unit
                && has_table_title_below(&kinds, source, table_pos);
            for i in first..=last {
                let pos = table_positions[i];
                let range = if caption_below {
                    (pos + 1)..(pos + 2).min(source.len())
                } else if let Some(start) = starts[i] {
                    start..pos
                } else {
                    continue;
                };
                for idx in range {
                    if matches!(kinds[idx].as_str(), "text" | "caption") {
                        kinds[idx] = "table_caption".into();
                    }
                }
            }
            first = last + 1;
        }
    }
    for i in 0..source.len() {
        if matches!(kinds[i].as_str(), "image" | "chart")
            && i + 1 < source.len()
            && kinds[i + 1] == "text"
        {
            let text = plain(&source[i + 1].content).trim().to_lowercase();
            let prefixes: &[&str] = match kinds[i].as_str() {
                "image" => &["图", "fig"],
                _ => &["图", "fig", "chart"],
            };
            if prefixes.iter().any(|s| text.starts_with(s)) {
                kinds[i + 1] = "caption".into();
            }
        }
    }
    let original = kinds.clone();
    for i in 0..source.len() {
        if original[i] != "caption" {
            continue;
        }
        let parent = (0..i)
            .rev()
            .find(|j| original[*j] != "caption")
            .filter(|j| matches!(original[*j].as_str(), "image" | "table" | "chart"))
            .or_else(|| {
                (i + 1..source.len())
                    .find(|j| original[*j] != "caption")
                    .filter(|j| matches!(original[*j].as_str(), "image" | "table" | "chart"))
            });
        kinds[i] = parent
            .map(|j| format!("{}_caption", original[j]))
            .unwrap_or_else(|| "text".into());
    }
    kinds
}
fn convert(b: body::Block, k: &str) -> Result<Option<Block>> {
    let empty = match &b.content {
        Content::Spans(v) => v.is_empty(),
        Content::Blocks(v) => v.is_empty(),
        Content::Text(s) => s.is_empty(),
        Content::None => true,
    };
    if empty && !matches!(k, "image" | "chart") {
        return Ok(None);
    }
    let mut block = match b.content {
        Content::Spans(s) => Block::lines(k, inline(s)),
        Content::Text(s) => match k {
            "code" => Block::lines("code", vec![Span::text("text", s)]),
            "table" => Block::lines(
                "table_body",
                vec![Span {
                    html: Some(html::clean(&s)?),
                    kind: "table".into(),
                    ..Default::default()
                }],
            ),
            "chart" => Block::lines(
                "chart_body",
                vec![Span {
                    image_base64: b.image_base64.clone(),
                    ..Span::text("chart", s)
                }],
            ),
            _ => Block::lines(k, vec![Span::text(k, s)]),
        },
        Content::Blocks(children) => {
            let mut converted = vec![];
            for child in children {
                let ck = kind(child.kind);
                if (k == "list" && matches!(ck, "text" | "list"))
                    || (k == "index" && matches!(ck, "text" | "index"))
                {
                    let prefix = child.list_label.clone().filter(|s| !s.is_empty());
                    if let Some(mut child) = convert(child, ck)? {
                        child.index = None;
                        if k == "list" {
                            child.anchor = None;
                            child.prefix = prefix;
                        }
                        converted.push(child);
                    }
                }
            }
            Block {
                kind: k.into(),
                blocks: Some(converted),
                ilevel: Some(b.ilevel.unwrap_or(0)),
                attribute: if k == "list" {
                    Some(b.attribute.unwrap_or("unordered").into())
                } else {
                    None
                },
                start: b.start,
                ..Default::default()
            }
        }
        Content::None => Block::default(),
    };
    if k == "image" {
        block = Block::lines(
            "image_body",
            vec![Span {
                kind: "image".into(),
                image_base64: b.image_base64,
                ..Default::default()
            }],
        );
    }
    if matches!(k, "title" | "text" | "interline_equation") {
        block.anchor = b
            .anchor
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
    }
    if k == "title" {
        block.level = Some(b.level.unwrap_or(1));
        block.is_numbered_style = Some(b.is_numbered_style.unwrap_or(false));
        block.section_number = b.section_number;
        block.depth = if matches!(b.kind, Kind::DocTitle) {
            0
        } else {
            (block.level.unwrap() - 1).max(1)
        };
    }
    Ok(Some(block))
}
fn table_chain_has_caption_at_end(page_kinds: &[(usize, String)], mut pos: usize, step: isize) -> bool {
    let len = page_kinds.len() as isize;
    loop {
        let mut cursor = pos as isize + step;
        while cursor >= 0 && cursor < len {
            let k = page_kinds[cursor as usize].1.as_str();
            if !matches!(k, "caption" | "table_caption") {
                break;
            }
            cursor += step;
        }
        if cursor == pos as isize + step {
            return false;
        }
        if cursor < 0 || cursor >= len {
            return true;
        }
        let k = page_kinds[cursor as usize].1.as_str();
        if k != "table_body" && k != "table" {
            if step < 0 && matches!(k, "image_body" | "chart_body" | "image" | "chart") {
                let first_cap = (cursor - step) as usize;
                return page_kinds[first_cap].1 == "table_caption";
            }
            return true;
        }
        pos = cursor as usize;
    }
}

fn group(
    mut blocks: Vec<Block>,
    media: &str,
    page_kinds: &[(usize, String)],
) -> (Vec<Block>, Vec<Block>) {
    let body = format!("{media}_body");
    let caption = format!("{media}_caption");
    let indices = blocks
        .iter()
        .enumerate()
        .filter(|(_, b)| b.kind == body)
        .map(|(i, _)| i)
        .collect::<Vec<_>>();
    let caps = blocks
        .iter()
        .filter(|b| b.kind == caption)
        .map(|b| b.index.unwrap())
        .collect::<BTreeSet<_>>();
    let mut assigned = BTreeMap::<usize, Vec<usize>>::new();
    for (i, b) in blocks.iter().enumerate().filter(|(_, b)| b.kind == caption) {
        let at = b.index.unwrap();
        let mut min_diff = usize::MAX;
        let mut best_candidates = Vec::new();
        for &sub in &indices {
            let other = blocks[sub].index.unwrap();
            let (a, z) = (at.min(other), at.max(other));
            let diff = (z - a).saturating_sub(caps.range(a + 1..z).count());
            if diff < min_diff {
                min_diff = diff;
                best_candidates.clear();
                best_candidates.push(sub);
            } else if diff == min_diff {
                best_candidates.push(sub);
            }
        }
        let best = match best_candidates.len() {
            0 => None,
            1 => Some(best_candidates[0]),
            _ if media == "table" => {
                let first = *best_candidates
                    .iter()
                    .min_by_key(|&&s| blocks[s].index.unwrap())
                    .unwrap();
                let last = *best_candidates
                    .iter()
                    .max_by_key(|&&s| blocks[s].index.unwrap())
                    .unwrap();
                let first_pos = page_kinds
                    .iter()
                    .position(|(idx, _)| *idx == blocks[first].index.unwrap());
                let last_pos = page_kinds
                    .iter()
                    .position(|(idx, _)| *idx == blocks[last].index.unwrap());
                if let (Some(fp), Some(lp)) = (first_pos, last_pos) {
                    let first_has_above = table_chain_has_caption_at_end(page_kinds, fp, -1);
                    let last_has_below = table_chain_has_caption_at_end(page_kinds, lp, 1);
                    Some(if first_has_above || !last_has_below {
                        last
                    } else {
                        first
                    })
                } else {
                    Some(last)
                }
            }
            _ => Some(best_candidates[0]),
        };
        if let Some(best) = best {
            assigned.entry(best).or_default().push(i);
        }
    }
    let mut used = BTreeSet::new();
    let mut out = vec![];
    for i in indices {
        let bi = blocks[i].index.unwrap();
        let mut selected = assigned.remove(&i).unwrap_or_default();
        selected.sort_by_key(|j| std::cmp::Reverse(blocks[*j].index.unwrap()));
        let mut keep: Vec<usize> = vec![];
        for j in selected {
            if let Some(prev) = keep.last().copied() {
                let prev = blocks[prev].index.unwrap();
                let now = blocks[j].index.unwrap();
                if prev != now + 1 && !(prev == now + 2 && now + 1 == bi) {
                    break;
                }
            }
            keep.push(j);
        }
        keep.push(i);
        keep.sort_by_key(|j| blocks[*j].index);
        let mut children = vec![];
        for j in keep {
            used.insert(j);
            children.push(std::mem::take(&mut blocks[j]));
        }
        out.push(Block {
            kind: media.into(),
            index: Some(bi),
            blocks: Some(children),
            ..Default::default()
        });
    }
    let mut rest = vec![];
    for (i, mut b) in blocks.into_iter().enumerate() {
        if !used.contains(&i) {
            b.kind = "text".into();
            rest.push(b);
        }
    }
    (out, rest)
}
pub fn middle(pages: Vec<Vec<body::Block>>, version: &str) -> Result<Output> {
    let mut output = Output {
        middle: Middle {
            pdf_info: vec![],
            backend: "office",
            version: version.into(),
        },
        assets: BTreeMap::new(),
    };
    for (page_idx, source) in pages.into_iter().enumerate() {
        let kinds = types(&source);
        let mut regular = vec![];
        let mut discarded = vec![];
        let mut media = BTreeMap::<&str, Vec<Block>>::new();
        let mut page_kinds = Vec::new();
        for (index, (source, k)) in source.into_iter().zip(kinds).enumerate() {
            if let Some(mut b) = convert(source, &k)? {
                b.index = Some(index);
                page_kinds.push((index, b.kind.clone()));
                match b.kind.as_str() {
                    "image_body" | "image_caption" => media.entry("image").or_default().push(b),
                    "table_body" | "table_caption" => media.entry("table").or_default().push(b),
                    "chart_body" | "chart_caption" => media.entry("chart").or_default().push(b),
                    "header" | "footer" | "page_footnote" => discarded.push(b),
                    _ => regular.push(b),
                }
            }
        }
        for k in ["image", "chart", "table"] {
            let (mut grouped, mut rest) =
                group(media.remove(k).unwrap_or_default(), k, &page_kinds);
            regular.append(&mut grouped);
            regular.append(&mut rest);
        }
        regular.sort_by_key(|b| b.index);
        for b in &mut regular {
            html::save_images(b, &mut output.assets)?;
        }
        output.middle.pdf_info.push(Page {
            para_blocks: regular,
            discarded_blocks: discarded,
            page_idx,
        });
    }
    let mut counters = BTreeMap::<i64, BigInt>::new();
    for page in &mut output.middle.pdf_info {
        for b in &mut page.para_blocks {
            if b.kind != "title" || b.depth == 0 {
                continue;
            }
            let mut parts = None;
            if b.is_numbered_style == Some(true) {
                if let Some(value) = b
                    .section_number
                    .as_deref()
                    .and_then(|s| s.parse::<BigInt>().ok())
                {
                    counters.clear();
                    counters.insert(1, value);
                    continue;
                }
                for ancestor in 1..b.depth {
                    let n = counters.entry(ancestor).or_default();
                    if *n == BigInt::from(0) {
                        *n = BigInt::from(1);
                    }
                }
                *counters.entry(b.depth).or_default() += 1;
                for (k, v) in &mut counters {
                    if *k > b.depth {
                        *v = BigInt::from(0);
                    }
                }
                b.section_number = Some(
                    (1..=b.depth)
                        .map(|k| counters[&k].to_string())
                        .collect::<Vec<_>>()
                        .join("."),
                );
            } else if let Some(s) = b.spans().next().and_then(|s| s.content.as_deref()) {
                let s = s.trim();
                let prefix = s
                    .chars()
                    .take_while(|c| *c == '.' || crate::docx::decimal(*c).is_some())
                    .collect::<String>();
                let pieces = prefix
                    .trim_end_matches('.')
                    .split('.')
                    .map(|s| {
                        crate::docx::integer_text(Some(s)).and_then(|s| s.parse::<BigInt>().ok())
                    })
                    .collect::<Option<Vec<_>>>();
                if pieces.as_ref().is_some_and(|p| p.len() == b.depth as usize) {
                    parts = pieces;
                }
            }
            if let Some(parts) = parts {
                let depth = parts.len() as i64;
                for (i, v) in parts.into_iter().enumerate() {
                    counters.insert(i as i64 + 1, v);
                }
                for (k, v) in &mut counters {
                    if *k > depth {
                        *v = BigInt::from(0);
                    }
                }
            }
        }
    }
    let anchors = output
        .middle
        .pdf_info
        .iter()
        .flat_map(|p| &p.para_blocks)
        .filter_map(|b| b.anchor.clone())
        .collect::<BTreeSet<_>>();
    fn link(b: &mut Block, anchors: &BTreeSet<String>) {
        for c in b.blocks.iter_mut().flatten() {
            if c.kind == "index" {
                link(c, anchors);
            } else if c.kind == "text" && c.anchor.as_ref().is_none_or(|s| !anchors.contains(s)) {
                c.anchor = None;
            }
        }
    }
    if !anchors.is_empty() {
        for page in &mut output.middle.pdf_info {
            for b in &mut page.para_blocks {
                if b.kind == "index" {
                    link(b, &anchors);
                }
            }
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::docx::body::{Block as BodyBlock, Content, Kind};
    use crate::docx::spans::Span as InlineSpan;

    fn text_block(s: &str) -> BodyBlock {
        BodyBlock::new(
            Kind::Text,
            Content::Spans(vec![InlineSpan::Text {
                content: s.to_owned(),
                styles: vec![],
            }]),
        )
    }

    fn table_block(html: &str) -> BodyBlock {
        BodyBlock::new(Kind::Table, Content::Text(html.to_owned()))
    }

    #[test]
    fn table_title_and_unit_after_a_figure_belong_to_the_table() {
        for kind in [Kind::Image, Kind::Chart] {
            for title in [Kind::Text, Kind::Caption] {
                let page = vec![
                    BodyBlock::new(kind, Content::None),
                    BodyBlock { kind: title, ..text_block("表1 销售数据") },
                    text_block("单位：万元"),
                    table_block("<table><tr><td>1</td></tr></table>"),
                ];
                let out = middle(vec![page], "test").unwrap();
                let table = out.middle.pdf_info[0]
                    .para_blocks
                    .iter()
                    .find(|b| b.kind == "table")
                    .unwrap();
                let captions = table.blocks.iter().flatten()
                    .filter(|b| b.kind == "table_caption")
                    .count();
                assert_eq!(captions, 2);
            }
        }
    }

    #[test]
    fn consecutive_tables_promote_title_and_unit_lines_to_following_table() {
        let page = vec![
            text_block("表1 收入情况"),
            text_block("单位：万元"),
            table_block("<table><tr><td>1</td></tr></table>"),
            text_block("表2 支出情况"),
            text_block("单位：万元"),
            table_block("<table><tr><td>2</td></tr></table>"),
        ];
        let out = middle(vec![page], "test").unwrap();
        let tables: Vec<_> = out.middle.pdf_info[0]
            .para_blocks
            .iter()
            .filter(|b| b.kind == "table")
            .collect();
        assert_eq!(tables.len(), 2);
        let caps = |t: &Block| -> Vec<String> {
            t.blocks
                .iter()
                .flatten()
                .filter(|b| b.kind == "table_caption")
                .map(|b| {
                    b.lines
                        .iter()
                        .flatten()
                        .flat_map(|l| &l.spans)
                        .filter_map(|s| s.content.as_deref())
                        .collect::<String>()
                })
                .collect()
        };
        assert_eq!(caps(tables[0]), vec!["表1 收入情况", "单位：万元"]);
        assert_eq!(caps(tables[1]), vec!["表2 支出情况", "单位：万元"]);
    }

    #[test]
    fn consecutive_tables_infer_caption_below_and_skip_prose() {
        let page = vec![
            table_block("<table><tr><td>1</td></tr></table>"),
            text_block("Table 1 Revenue"),
            table_block("<table><tr><td>2</td></tr></table>"),
            text_block("Table 2 Cost"),
        ];
        let out = middle(vec![page], "test").unwrap();
        let tables: Vec<_> = out.middle.pdf_info[0]
            .para_blocks
            .iter()
            .filter(|b| b.kind == "table")
            .collect();
        assert_eq!(tables.len(), 2);
        assert_eq!(
            tables[0]
                .blocks
                .iter()
                .flatten()
                .filter(|b| b.kind == "table_caption")
                .count(),
            1
        );
        assert_eq!(
            tables[1]
                .blocks
                .iter()
                .flatten()
                .filter(|b| b.kind == "table_caption")
                .count(),
            1
        );

        let prose_page = vec![
            table_block("<table><tr><td>1</td></tr></table>"),
            text_block("表明公司盈利能力持续增强。"),
            text_block("Table 1 shows the breakdown of expenses."),
        ];
        let kinds = types(&prose_page);
        assert_eq!(kinds[1], "text");
        assert_eq!(kinds[2], "text");
    }
}
