//! Read the indexed Word 97 FFN table without shifting later font references.
use super::{fib::Pair, formatting::sprms};

pub(super) struct Font {
    name: String,
    charset: u8,
}

pub(super) fn parse(table: &[u8], pair: Pair) -> Vec<Font> {
    let start = pair.fc as usize;
    let Some(data) = table.get(start..start.saturating_add(pair.lcb as usize)) else {
        return vec![];
    };
    if data.len() < 4 || data[2..4] != [0, 0] {
        return vec![];
    }
    let mut fonts = vec![];
    let mut rest = &data[4..];
    for _ in 0..u16::from_le_bytes([data[0], data[1]]) {
        let Some(&size) = rest.first() else {
            break;
        };
        let length = usize::from(size) + 1;
        if length < 42 || length > rest.len() {
            break;
        }
        let name: Vec<_> = rest[40..length]
            .chunks_exact(2)
            .map(|p| u16::from_le_bytes([p[0], p[1]]))
            .take_while(|&u| u != 0)
            .collect();
        fonts.push(Font {
            name: String::from_utf16_lossy(&name),
            charset: rest[4],
        });
        rest = &rest[length..];
    }
    fonts
}

pub(super) fn symbol(fonts: &[Font], chpx: &[u8], prm: &[u8]) -> Option<String> {
    let mut selected = None;
    let mut enabled = false;
    for (opcode, data) in sprms(chpx).into_iter().chain(sprms(prm)) {
        match (opcode, data) {
            (0x6a09, &[a, b, c, d]) => {
                selected = Some((u16::from_le_bytes([a, b]), u16::from_le_bytes([c, d])));
                enabled = true;
            }
            (0x0855, &[value]) if value <= 1 => enabled = value == 1,
            _ => {}
        }
    }
    let (index, code) = selected?;
    if !enabled {
        return None;
    }
    let font = fonts.get(index as usize)?;
    let decoded = crate::docx::tables::word_symbol(&font.name, u32::from(code));
    if !decoded.is_empty() {
        return Some(decoded);
    }
    let name = rapiddoc_core::symbol::normalized_name(&font.name);
    if font.charset == 2
        || name.is_empty()
        || matches!(
            name.as_str(),
            "opensymbol"
                | "symbol"
                | "symbolmt"
                | "symbolps"
                | "standardsymbolsl"
                | "standardsymbolsps"
                | "mtextra"
                | "wingdings"
                | "wingdings2"
                | "wingdings3"
                | "webdings"
        )
        || code == 0xfffd
    {
        return None;
    }
    static OTHER: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let text = char::from_u32(u32::from(code))?.to_string();
    let other = OTHER.get_or_init(|| regex::Regex::new(r"\p{C}").unwrap());
    (!other.is_match(&text)).then_some(text)
}

#[test]
fn binary_word_symbol_respects_piece_override() {
    let mut table = vec![0; 44];
    table[0] = 1;
    table.extend("Symbol\0".encode_utf16().flat_map(u16::to_le_bytes));
    table[4] = (table.len() - 5) as u8;
    let pair = Pair {
        fc: 0,
        lcb: table.len() as u32,
    };
    let fonts = parse(&table, pair);
    let chpx = [9, 0x6a, 0, 0, 0x61, 0xf0];
    assert_eq!(symbol(&fonts, &chpx, &[]).as_deref(), Some("α"));
    assert!(symbol(&fonts, &chpx, &[0x55, 8, 0]).is_none());
    assert!(parse(&table[..44], pair).is_empty());
    let regular = [Font {
        name: "Arial".into(),
        charset: 0,
    }];
    assert_eq!(
        symbol(&regular, &[9, 0x6a, 0, 0, 0xa9, 3], &[]).as_deref(),
        Some("Ω")
    );
    assert!(symbol(&regular, &chpx, &[]).is_none());
}
