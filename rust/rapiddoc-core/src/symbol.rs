//! Adobe Symbol slots from DocVortex 0.8.7 (MIT), matching foundation/_symbol_fonts.py.
//! The default decoder only maps Microsoft private-use bytes.
const SLOTS: [u16; 224] = [
    32, 33, 8704, 35, 8707, 37, 38, 8715, 40, 41, 8727, 43, 44, 8722, 46, 47, 48, 49, 50, 51, 52,
    53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 8773, 913, 914, 935, 916, 917, 934, 915, 919, 921,
    977, 922, 923, 924, 925, 927, 928, 920, 929, 931, 932, 933, 962, 937, 926, 936, 918, 91, 8756,
    93, 8869, 95, 0, 945, 946, 967, 948, 949, 966, 947, 951, 953, 981, 954, 955, 956, 957, 959,
    960, 952, 961, 963, 964, 965, 982, 969, 958, 968, 950, 123, 124, 125, 8764, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8364, 978,
    8242, 8804, 8260, 8734, 402, 9827, 9830, 9829, 9824, 8596, 8592, 8593, 8594, 8595, 176, 177,
    8243, 8805, 215, 8733, 8706, 8226, 247, 8800, 8801, 8776, 8230, 0, 0, 8629, 8501, 8465, 8476,
    8472, 8855, 8853, 8709, 8745, 8746, 8835, 8839, 8836, 8834, 8838, 8712, 8713, 8736, 8711, 174,
    169, 8482, 8719, 8730, 8901, 172, 8743, 8744, 8660, 8656, 8657, 8658, 8659, 9674, 9001, 174,
    169, 8482, 8721, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9002, 8747, 8992, 0, 8993, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0,
];

pub fn decode(font: &str, code: u32) -> Option<char> {
    if !(0xf020..=0xf0ff).contains(&code) {
        return None;
    }
    if !is_canonical(font) {
        return None;
    }
    decode_slot(code & 0xff)
}

/// Use only for runs explicitly set in the standard Symbol font.
pub fn decode_slot(slot: u32) -> Option<char> {
    let index = slot.checked_sub(0x20)? as usize;
    char::from_u32(*SLOTS.get(index)? as u32).filter(|&c| c != '\0')
}

pub fn is_canonical(font: &str) -> bool {
    matches!(
        normalized_name(font).as_str(),
        "symbol" | "symbolmt" | "symbolps" | "standardsymbolsl" | "standardsymbolsps"
    )
}

pub fn normalized_name(font: &str) -> String {
    let name = font.trim();
    let name = name
        .split_once('+')
        .filter(|(s, _)| s.len() == 6 && s.bytes().all(|c| c.is_ascii_uppercase()))
        .map_or(name, |(_, suffix)| suffix.trim());
    let lower = name.to_ascii_lowercase();
    let base = match lower.rsplit_once([',', '-']) {
        Some((family, style))
            if matches!(
                style.trim(),
                "regular"
                    | "bold"
                    | "italic"
                    | "oblique"
                    | "bolditalic"
                    | "boldoblique"
                    | "medium"
                    | "roman"
            ) =>
        {
            family
        }
        _ => &lower,
    };
    base.trim().replace([' ', '-'], "")
}

#[test]
fn symbol_pua_is_font_specific() {
    assert_eq!(decode("ABCDEF+SymbolMT-Bold", 0xf061), Some('α'));
    assert_eq!(decode("OpenSymbol", 0xf061), None);
    assert_eq!(decode("Symbol", 0x61), None);
    assert_eq!(decode("Symbol", 0xf0f0), None);
}
