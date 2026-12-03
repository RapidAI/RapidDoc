"""Recover out-of-range PDFium weights from embedded OpenType fonts."""

from ctypes import byref, c_size_t, c_ubyte, c_void_p, cast
from struct import unpack_from

import pypdfium2.raw as raw

_MAX_FONT_BYTES = 64 * 1024 * 1024


def _sfnt_weight(data, size):
    if size < 12 or unpack_from(">4s", data)[0] not in (b"\0\x01\0\0", b"OTTO", b"true"):
        return -1
    count, = unpack_from(">H", data, 4)
    end = 12 + count * 16
    if end > size:
        return -1
    for entry in range(12, end, 16):
        tag, offset, length = unpack_from(">4s4xII", data, entry)
        if tag == b"OS/2":
            if length < 6 or offset + length > size:
                return -1
            weight, = unpack_from(">H", data, offset + 4)
            return weight if 1 <= weight <= 1000 else -1
    return -1


def _embedded_weight(font):
    if raw.FPDFFont_GetIsEmbedded(font) != 1:
        return -1
    size = c_size_t()
    if not raw.FPDFFont_GetFontData(font, None, 0, byref(size)) or not 12 <= size.value <= _MAX_FONT_BYTES:
        return -1
    try:
        data = (c_ubyte * size.value)()
    except MemoryError:
        return -1
    written = c_size_t()
    if not raw.FPDFFont_GetFontData(font, data, size.value, byref(written)) or written.value > size.value:
        return -1
    return _sfnt_weight(data, written.value)


class FontWeights:
    """Cache by handle while the caller holds the PDFium lock for the page."""

    def __init__(self):
        self._objects = {}
        self._fonts = {}

    def resolve(self, weight, obj, address):
        if weight <= 1000:
            return weight if weight > 0 else -1
        if not address:
            return -1
        if address not in self._objects:
            font = raw.FPDFTextObj_GetFont(obj)
            font_address = cast(font, c_void_p).value
            if not font_address:
                self._objects[address] = -1
            else:
                if font_address not in self._fonts:
                    self._fonts[font_address] = _embedded_weight(font)
                self._objects[address] = self._fonts[font_address]
        return self._objects[address]
