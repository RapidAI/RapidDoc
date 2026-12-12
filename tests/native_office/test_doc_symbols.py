"""Word 97 symbol tests using an in-memory FIB, CLX and font table."""
import struct

import pytest

from rapid_doc._vendor.docvortex_core.analyzers.native.office.doc.doc_converter import DocConverter
from rapid_doc._vendor.docvortex_core.analyzers.native.office.doc.fib import parse_fib
from rapid_doc._vendor.docvortex_core.analyzers.native.office.doc.parser import parse_doc_document
from rapid_doc._vendor.docvortex_core.analyzers.native.office.doc.sprm import chpx_symbol


def test_symbol_sprm_precedence():
    symbol = struct.pack("<HHH", 0x6A09, 1, 0xF057)
    assert chpx_symbol(symbol) == (1, 0xF057)
    assert chpx_symbol(symbol, struct.pack("<HB", 0x0855, 0)) is None
    assert chpx_symbol(symbol[:5]) is None


@pytest.mark.parametrize("font,charset,slot,expected", [
    ("Symbol", 2, 0xF057, "Ω"),
    ("Arial", 0, 0x03A9, "Ω"),
    ("OpenSymbol", 0, 0xF057, "("),
    ("Marlett", 2, 0x61, "("),
])
def test_doc_binary_symbol_placeholder(font, charset, slot, expected):
    text = "200M(\r"
    raw = text.encode("utf-16le")
    ffn = bytes(3) + bytes([charset]) + bytes(35) + (font + "\0").encode("utf-16le")
    fonts = struct.pack("<HHB", 1, 0, len(ffn)) + ffn
    prm = struct.pack("<HHH", 0x6A09, 0, slot)
    piece = struct.pack("<IIHIH", 0, len(text), 0, 1024, 1)
    clx = b"\x01" + struct.pack("<H", len(prm)) + prm + b"\x02" + struct.pack("<I", len(piece)) + piece
    word = bytearray(1024)
    struct.pack_into("<HH", word, 0, 0xA5EC, 0xC1)
    struct.pack_into("<H", word, 6, 0x409)
    struct.pack_into("<H", word, 10, 0x204)
    struct.pack_into("<II", word, 24, 1024, 1024 + len(raw))
    struct.pack_into("<H", word, 32, 14)
    struct.pack_into("<HI", word, 62, 11, 1024 + len(raw))
    struct.pack_into("<I", word, 76, len(text))
    struct.pack_into("<H", word, 108, 75)
    struct.pack_into("<II", word, 110 + 8*15, len(clx), len(fonts))
    struct.pack_into("<II", word, 110 + 8*33, 0, len(clx))
    data = bytes(word) + raw
    pages = DocConverter._document_pages(parse_doc_document(data, clx + fonts, b"", parse_fib(data)))
    assert pages[0][0]["content"][0]["content"] == "200M" + expected
