# Adapted from DocVortex 0.8.7 (MIT).
"""Office 和 PDF 共用的旧式符号字体单字节解码。"""

import re
import unicodedata

# Unicode Consortium 的 Adobe symbol.txt；连续区段从左侧槽位开始，跳过所有私用字形。
# 对有多个 Unicode 表示的希腊字母统一采用字母码位。
ADOBE_SYMBOL_TO_UNICODE: dict[int, int] = {
    start + offset: ord(char)
    for start, chars in (
        (0x20, " !∀#∃%&∋()∗+,−./"),
        (0x30, "0123456789:;<=>?"),
        (0x40, "≅ΑΒΧΔΕΦΓΗΙϑΚΛΜΝΟ"),
        (0x50, "ΠΘΡΣΤΥςΩΞΨΖ[∴]⊥_"),
        (0x61, "αβχδεφγηιϕκλμνο"),
        (0x70, "πθρστυϖωξψζ{|}∼"),
        (0xA0, "€ϒ′≤⁄∞ƒ♣♦♥♠↔←↑→↓"),
        (0xB0, "°±″≥×∝∂•÷≠≡≈…"),
        (0xBF, "↵"),
        (0xC0, "ℵℑℜ℘⊗⊕∅∩∪⊃⊇⊄⊂⊆∈∉"),
        (0xD0, "∠∇®©™∏√⋅¬∧∨⇔⇐⇑⇒⇓"),
        (0xE0, "◊〈®©™∑"),
        (0xF1, "〉∫⌠"),
        (0xF5, "⌡"),
    )
    for offset, char in enumerate(chars)
}

# 与 MathType MTEF 解码器中已验证的 MT Extra 槽位一致。
_MT_EXTRA = {
    0x20: " ",
    0x3C: "◃",
    0x3E: "▹",
    0x43: "∐",
    0x44: "ƛ",
    0x49: "∩",
    0x4B: "…",
    0x4C: "⋯",
    0x4D: "⋮",
    0x4E: "⋰",
    0x4F: "⋱",
    0x51: "∵",
    0x55: "∪",
    0x60: "‵",
    0x61: "↦",
    0x62: "↕",
    0x63: "⇕",
    0x66: "≻",
    0x68: "ℏ",
    0x6C: "ℓ",
    0x6D: "∓",
    0x6F: "∘",
    0x70: "≺",
}
_SYMBOL_NAMES = {"symbol", "symbolmt", "symbolps", "standardsymbolsl", "standardsymbolsps"}
_DINGBAT_NAMES = {"wingdings": "Wingdings", "wingdings2": "Wingdings 2", "wingdings3": "Wingdings 3", "webdings": "Webdings"}
_STYLE = re.compile(r"[,-]\s*(?ai:regular|bold|italic|oblique|bolditalic|boldoblique|medium|roman)$")


def normalize_symbol_font_name(font_name: str) -> str:
    """剥离 PDF 子集前缀和已知样式后缀，统一字体名的大小写和分隔符。"""
    name = re.sub(r"^[A-Z]{6}\+", "", font_name.strip()).strip()
    return _STYLE.sub("", name).strip().lower().replace(" ", "").replace("-", "")


def is_canonical_symbol_font(font_name: str) -> bool:
    """仅识别使用标准 Adobe Symbol 槽位的字体族。"""
    return normalize_symbol_font_name(font_name) in _SYMBOL_NAMES


def decode_canonical_symbol_byte(slot: int) -> int | None:
    """查询标准 Symbol 槽位，未定义及私用字形返回空值。"""
    return ADOBE_SYMBOL_TO_UNICODE.get(slot)


def decode_canonical_symbol_pua(font_name: str, code: int) -> int | None:
    """仅对标准 Symbol 字体折叠微软私用区的单字节映射。"""
    if 0xF020 <= code <= 0xF0FF and is_canonical_symbol_font(font_name):
        return decode_canonical_symbol_byte(code & 0xFF)
    return None


def decode_office_symbol(font_name: str, code: int, *, allow_unicode_font: bool = False) -> str | None:
    """按显式字体解码符号；DOC 可另外接受普通字体的有效 BMP 字符。"""
    name = normalize_symbol_font_name(font_name)
    slot = code & 0xFF if 0xF020 <= code <= 0xF0FF else code
    if name in _SYMBOL_NAMES:
        cp = decode_canonical_symbol_byte(slot)
        return chr(cp) if cp is not None else None
    if name == "mtextra":
        return _MT_EXTRA.get(slot)
    if name in _DINGBAT_NAMES:
        try:
            from mammoth.docx.dingbats import dingbats
        except ImportError:
            return None
        font = _DINGBAT_NAMES[name]
        target = dingbats.get((font, code))
        if target is None and 0xF000 <= code <= 0xF0FF:
            target = dingbats.get((font, code & 0xFF))
        # Unicode 的 C 类包含代理项、私用码和控制字符，已映射的可见字符可在补充平面。
        if (
            target is not None
            and 0x20 <= target <= 0x10FFFF
            and target != 0xFFFD
            and not unicodedata.category(chr(target)).startswith("C")
        ):
            return chr(target)
        return None
    if not (allow_unicode_font and font_name.strip() and name != "opensymbol"):
        return None
    if 0x20 <= code <= 0xFFFF and code != 0xFFFD and not unicodedata.category(chr(code)).startswith("C"):
        return chr(code)
    return None
