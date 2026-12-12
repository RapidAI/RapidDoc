"""Decode tall non-interlaced PNGs in bounded bands for lossless pagination."""
import struct
import zlib

import numpy as np
from PIL import Image

from ._pagination_image import _check_pixels
from ._vendor.docvortex_core.document.pdf.long_page_vector import PaginationLimitError

_MIN_PIXELS = 4_000_000
_BAND_BYTES = 2 * 1024 * 1024
_MODES = {0: "L", 2: "RGB", 6: "RGBA"}


def probe(data, ratio):
    if len(data) < 33 or not data.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"):
        return None
    width, height, bits, kind, compression, filters, interlace = struct.unpack_from(">IIBBBBB", data, 16)
    if (bits != 8 or kind not in _MODES or compression or filters or interlace
            or width * height < _MIN_PIXELS or height <= 1.5 * width * ratio
            or width > 65536 or height > 2_000_000):
        return None
    _check_pixels(width, height)
    # Leave profiles, orientation, transparency keys, animation and palettes to Pillow.
    pos = 8
    view = memoryview(data)
    while pos + 12 <= len(data):
        length, tag = struct.unpack_from(">I4s", data, pos)
        end = pos + 8 + length
        if end + 4 > len(data):
            raise ValueError("Truncated PNG chunk")
        if tag not in (b"IHDR", b"IDAT", b"IEND", b"pHYs", b"sRGB", b"gAMA", b"cHRM"):
            return None
        if tag == b"IHDR" and pos != 8:
            raise ValueError("Duplicate PNG header")
        if zlib.crc32(view[pos + 4:end]) != struct.unpack_from(">I", data, end)[0]:
            raise ValueError("Invalid PNG checksum")
        pos = end + 4
        if tag == b"IEND":
            if length or pos != len(data):
                raise ValueError("Invalid PNG end")
            return width, height, _MODES[kind]
    raise ValueError("Missing PNG end")


def _compressed_parts(data):
    view = memoryview(data)
    pos = 33
    while pos < len(data):
        length, tag = struct.unpack_from(">I4s", data, pos)
        end = pos + 8 + length
        if tag == b"IDAT":
            for start in range(pos + 8, end, 65536):
                yield view[start:min(start + 65536, end)]
        pos = end + 4


def _bands(data, width, height, mode):
    stride = width * len(mode) + 1
    rows = max(1, _BAND_BYTES // stride)
    decoder = zlib.decompressobj()
    top = 0
    previous = b""
    buf = bytearray()
    for part in _compressed_parts(data):
        while part:
            count = min(rows, height - top)
            buf.extend(decoder.decompress(part, max(1, count * stride - len(buf))))
            if decoder.unused_data or (not count and buf):
                raise ValueError("Excess PNG data")
            part = decoder.unconsumed_tail
            if not count or len(buf) < count * stride:
                continue
            # Seed Pillow's native PNG unfilter with the preceding reconstructed
            # row so Up, Average and Paeth remain exact across band boundaries.
            prefix = int(bool(previous))
            payload = zlib.compress(previous + buf, level=0)
            with Image.frombytes(mode, (width, count + prefix), payload, "zip", mode) as decoded:
                with decoded.crop((0, prefix, width, count + prefix)) as band:
                    with band.crop((0, count - 1, width, count)) as last:
                        previous = b"\0" + last.tobytes()
                    if mode == "RGBA":
                        with Image.new("RGB", band.size, "white") as rgb:
                            with band.getchannel("A") as alpha:
                                rgb.paste(band, mask=alpha)
                            yield top, rgb.tobytes()
                    else:
                        with band.convert("RGB") as rgb:
                            yield top, rgb.tobytes()
            buf.clear()
            top += count
    if top != height or buf or not decoder.eof:
        raise ValueError("Incomplete PNG data")


def scan(data, info, spool):
    width, height, mode = info
    occupied = np.empty(height, dtype=np.bool_)
    for top, pixels in _bands(data, width, height, mode):
        spool.write(pixels)
        rows = np.frombuffer(pixels, dtype=np.uint8).reshape(-1, width * 3)
        occupied[top:top + len(rows)] = rows.min(axis=1) < 246
    edges = np.flatnonzero(np.diff(occupied, prepend=False, append=False))
    if edges.size > 200_000:
        raise PaginationLimitError("image_interval_budget")
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


def encode(spool, size):
    compressor = zlib.compressobj(level=1)
    parts = []
    while size:
        pixels = spool.read(min(_BAND_BYTES, size))
        if not pixels:
            raise ValueError("Incomplete RGB band")
        parts.append(compressor.compress(pixels))
        size -= len(pixels)
    parts.append(compressor.flush())
    return b"".join(parts)
