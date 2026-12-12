# Adapted from DocVortex 0.8.7 (MIT).
"""验证 Office 与 PDF 共享的字体白名单和字符码边界。"""

import pytest

from rapid_doc._vendor.docvortex_core.foundation._symbol_fonts import (
    ADOBE_SYMBOL_TO_UNICODE,
    decode_canonical_symbol_pua,
    decode_office_symbol,
    is_canonical_symbol_font,
)


@pytest.mark.parametrize(
    "name",
    [
        "Symbol",
        "  ABCDEF+SymbolMT,Italic  ",
        "SymbolPS-BoldOblique",
        "Standard Symbols L",
        "Standard-Symbols-PS,Medium",
    ],
)
def test_canonical_symbol_aliases(name: str) -> None:
    """所有可信字体别名均按 Symbol 槽位解码单字节与私用码。"""
    assert is_canonical_symbol_font(name)
    assert decode_office_symbol(name, 0x57) == "Ω"
    assert decode_canonical_symbol_pua(name, 0xF057) == ord("Ω")
    assert decode_canonical_symbol_pua(name, 0x57) is None


@pytest.mark.parametrize("name", ["OpenSymbol", "ABCDEF+OpenSymbol-Bold", "Symbol-Unknown", "AbCDEF+Symbol", "", "Arial"])
def test_unknown_fonts_do_not_decode_private_slots(name: str) -> None:
    """混合来源字体、非标准前后缀和空字体不套用 Symbol 编码。"""
    assert not is_canonical_symbol_font(name)
    assert decode_canonical_symbol_pua(name, 0xF057) is None
    assert decode_office_symbol(name, 0xF057, allow_unicode_font=True) is None
    assert decode_office_symbol(name, 0x57) is None


def test_symbol_slots_and_office_dingbats() -> None:
    """核对希腊字母、工程符号、MT Extra 和四种 Dingbats 的已知槽位。"""
    for code, expected in {
        0x57: "Ω",
        0x6D: "μ",
        0x77: "ω",
        0xA3: "≤",
        0xA5: "∞",
        0xAB: "↔",
        0xB0: "°",
        0xB1: "±",
        0xB3: "≥",
        0xB4: "×",
        0xB7: "•",
        0xB8: "÷",
        0xB9: "≠",
        0xBB: "≈",
        0xC7: "∩",
        0xC8: "∪",
        0xD2: "®",
        0xD3: "©",
        0xD4: "™",
        0xD5: "∏",
        0xD6: "√",
        0xE2: "®",
        0xE3: "©",
        0xE4: "™",
        0xE5: "∑",
        0xF2: "∫",
    }.items():
        assert decode_office_symbol("Symbol", 0xF000 | code) == expected
    for name, code, expected in [
        ("MT Extra", 0x68, "ℏ"),
        ("Wingdings", 0x22, "✂"),
        ("Wingdings 2", 0x52, "☑"),
        ("Wingdings 3", 0x21, "⭠"),
        ("Webdings", 0x33, "⏴"),
        ("Webdings", 0x25, "🏆"),
    ]:
        assert decode_office_symbol(name, code) == decode_office_symbol(name, 0xF000 | code) == expected
    assert 0xF0 not in ADOBE_SYMBOL_TO_UNICODE
    assert all(0x20 <= cp <= 0xFFFF and not 0xE000 <= cp <= 0xF8FF for cp in ADOBE_SYMBOL_TO_UNICODE.values())


def test_unicode_font_fallback_is_doc_only_and_printable() -> None:
    """普通字体只在 DOC 的显式 Unicode 模式下接受可见 BMP 字符。"""
    assert decode_office_symbol("Arial", ord("Ω"), allow_unicode_font=True) == "Ω"
    assert decode_office_symbol("Arial", ord("Ω")) is None
    assert decode_office_symbol("OpenSymbol", ord("Ω"), allow_unicode_font=True) is None
    for code in (0, 0x7F, 0xAD, 0xD800, 0xE000, 0xF8FF, 0xFFFD, 0x10000):
        assert decode_office_symbol("Arial", code, allow_unicode_font=True) is None


def test_pdf_display_keeps_explicit_encodings_and_unknown_fonts():
    from rapid_doc._vendor.docvortex_core.document.pdf.text.extract import _display_character
    assert _display_character(0xF061, {"name": "ABCDEF+SymbolMT-Bold"}) == "α"
    assert _display_character(0xF061, {"name": "OpenSymbol"}) == "\uf061"
    assert _display_character(0x61, {"name": "Symbol"}) == "a"
