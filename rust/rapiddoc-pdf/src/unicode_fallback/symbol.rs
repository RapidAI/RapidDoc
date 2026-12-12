//! Verify embedded Symbol glyphs using post 2.0 names, never inferred glyph IDs.
//! Adapted from DocVortex 0.8.7 (MIT).
use super::{glyph, resolved, Dictionary, Document};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use ttf_parser::{Face, PlatformId, Tag};
use unicode_normalization::UnicodeNormalization;

#[derive(Default)]
pub(super) struct Probe {
    pub blocked: bool,
    pub slots: BTreeMap<u32, (u32, u32)>,
    pub occupied: BTreeSet<u32>,
    pub next: u32,
}

fn embedded(d: &Document, font: &Dictionary) -> Option<Vec<u8>> {
    let desc = resolved(d, font.get(b"FontDescriptor").ok()?)?
        .as_dict()
        .ok()?;
    let stream = resolved(d, desc.get(b"FontFile2").ok()?)?
        .as_stream()
        .ok()?;
    const MAX: usize = 2 * 1024 * 1024;
    if stream.content.len() > MAX {
        return None;
    }
    if !stream.dict.has(b"Filter") {
        return Some(stream.content.clone());
    }
    if stream.dict.get(b"Filter").ok()?.as_name().ok()? != b"FlateDecode" {
        return None;
    }
    let mut bytes = Vec::new();
    flate2::read::ZlibDecoder::new(stream.content.as_slice())
        .take(MAX as u64 + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    (bytes.len() <= MAX).then_some(bytes)
}

fn letter(name: &str) -> Option<char> {
    if name.split('.').next()?.contains('_') || name.starts_with("glyph") {
        return None;
    }
    let value = match name {
        "prime" => '′',
        "parenleftbig" => '(',
        "parenrightbig" => ')',
        _ => glyph(name.as_bytes())?,
    };
    if std::iter::once(value).nfkc().count() != 1 {
        return None;
    }
    Some(match value {
        'Ω' => 'Ω',
        '∆' => 'Δ',
        'µ' => 'μ',
        c => c,
    })
}

#[test]
fn glyph_names_require_one_normalized_scalar() {
    assert_eq!(letter("parenleftbig"), Some('('));
    assert_eq!(letter("prime"), Some('′'));
    assert_eq!(letter("uniFB01"), None);
    assert_eq!(letter("A_B"), None);
}

pub(super) fn annotate(
    d: &Document,
    font: &Dictionary,
    map: &mut BTreeMap<u8, Vec<u8>>,
    probe: &mut Probe,
) -> Option<()> {
    let bytes = embedded(d, font)?;
    let face = Face::parse(&bytes, 0).ok()?;
    if !face
        .raw_face()
        .table(Tag::from_bytes(b"post"))?
        .starts_with(&[0, 2, 0, 0])
    {
        return None;
    }
    let tables = face.tables().cmap?.subtables;
    if tables.len() > 64 {
        return None;
    }
    for (&code, dest) in map.iter_mut() {
        let mut names = BTreeSet::new();
        for table in tables {
            let mac = table.platform_id == PlatformId::Macintosh && table.encoding_id == 0;
            if !mac
                && !(table.platform_id == PlatformId::Windows && table.encoding_id == 0)
                && !table.is_unicode()
            {
                continue;
            }
            for slot in [code as u32, 0xf000 | code as u32] {
                if mac && slot > 255 {
                    continue;
                }
                if let Some(id) = table.glyph_index(slot) {
                    names.insert(face.glyph_name(id).unwrap_or(".notdef"));
                }
            }
        }
        let targets: BTreeSet<_> = names.iter().map(|n| letter(n)).collect();
        if targets.len() != 1 || targets.contains(&None) {
            probe.blocked |= names.len() > 1;
            continue;
        }
        let target = targets.first().copied().flatten()? as u32;
        let [hi, lo] = dest.as_slice() else { continue };
        let original = u16::from_be_bytes([*hi, *lo]) as u32;
        if original == target || (original > 255 && !(0xf020..=0xf0ff).contains(&original)) {
            continue;
        }
        while probe.occupied.contains(&probe.next) {
            probe.next += 1;
        }
        if probe.next >= 0xf900 {
            return None;
        }
        probe.slots.insert(probe.next, (original, target));
        *dest = (probe.next as u16).to_be_bytes().to_vec();
        probe.next += 1;
    }
    Some(())
}
