# Stripe cropping adapted from DocVortex c5aa46c (MIT).
"""Render long PDF pages in bounded PDFium bitmaps."""

from contextlib import closing
import math
import zlib

import numpy as np

from ._vendor.docvortex_core.document.pdf.long_page_vector import PaginationLimitError, VectorUnsupported

_MAX_WIDTH = 1440
_STRIPE_ROWS = 1024
_GUARD_ROWS = 2
MAX_RASTER_PIXELS = 100_000_000


def _crop_points(rows, scale):
    # PDFium's wrapper rounds cropping offsets up in device pixels.
    points = rows / scale
    while math.ceil(points * scale) > rows:
        points = math.nextafter(points, 0.)
    return points


class RasterPage:
    def __init__(self, page, width, height, dpi, pixel_budget):
        self.page = page
        pdfium_width, pdfium_height = page.get_size()
        if abs(pdfium_width - width) > 0.01 or abs(pdfium_height - height) > 0.01:
            raise VectorUnsupported("raster_geometry_mismatch")
        self.scale = min(dpi / 72, _MAX_WIDTH / pdfium_width)
        if pdfium_width * self.scale > _MAX_WIDTH:
            self.scale = math.nextafter(self.scale, 0.)
        self.width = math.ceil(pdfium_width * self.scale)
        self.height = math.ceil(pdfium_height * self.scale)
        if self.width < 2 or self.height < 2:
            raise VectorUnsupported("raster_resolution_too_low")
        if self.width * self.height > pixel_budget:
            raise PaginationLimitError("raster_pixel_budget")

    def _stripes(self, start, end):
        for top in range(start, end, _STRIPE_ROWS):
            bottom = min(top + _STRIPE_ROWS, end)
            guard_top = max(0, top - _GUARD_ROWS)
            guard_bottom = min(self.height, bottom + _GUARD_ROWS)
            crop = (0, _crop_points(self.height - guard_bottom, self.scale),
                    0, _crop_points(guard_top, self.scale))
            with closing(self.page.render(scale=self.scale, crop=crop, draw_annots=False,
                                          limit_image_cache=True)) as bitmap:
                if bitmap.width != self.width or bitmap.height != guard_bottom - guard_top:
                    raise VectorUnsupported("raster_geometry_mismatch")
                with bitmap.to_pil() as rendered:
                    with rendered.crop((0, top - guard_top, self.width, bottom - guard_top)) as stripe:
                        yield top, bottom, stripe

    def occupied_rows(self):
        occupied = np.zeros(self.height, dtype=bool)
        with closing(self._stripes(0, self.height)) as stripes:
            for top, bottom, stripe in stripes:
                occupied[top:bottom] = np.asarray(stripe).min(axis=(1, 2)) < 246
        edges = np.flatnonzero(np.diff(occupied, prepend=False, append=False))
        return zip(edges[::2], edges[1::2])

    def encode(self, start, end):
        compressor = zlib.compressobj(level=1)
        payload = bytearray()
        with closing(self._stripes(start, end)) as stripes:
            for _, _, stripe in stripes:
                payload.extend(compressor.compress(stripe.tobytes()))
        payload.extend(compressor.flush())
        return bytes(payload)
