"""Lossless image slices and conservative extraction of full-page PDF images."""

import base64
from io import BytesIO
import math
import zlib

import numpy as np
from PIL import Image, ImageCms, ImageOps
from pypdf.generic import (
    ArrayObject, DecodedStreamObject, DictionaryObject, NameObject, NumberObject, StreamObject,
)

from ._vendor.docvortex_core.document.pdf.long_page_vector import PaginationLimitError, _inflate

_MAX_PIXELS = 64_000_000
_MAX_PROFILE_BYTES = 4 * 1024 * 1024


def _check_pixels(width, height):
    if not all(isinstance(value, int) and value > 0 for value in (width, height)):
        raise ValueError("Invalid image dimensions")
    if width * height > _MAX_PIXELS:
        raise PaginationLimitError("image_pixel_budget")


def normalized_image(data):
    with Image.open(BytesIO(data)) as source:
        _check_pixels(*source.size)
        if getattr(source, "n_frames", 1) != 1:
            raise ValueError("Select a single image before pagination")
        source_profile = source.info.get("icc_profile")
        image = ImageOps.exif_transpose(source)
    with image:
        if source_profile:
            if len(source_profile) > _MAX_PROFILE_BYTES:
                raise PaginationLimitError("image_color_profile_budget")
            profile = ImageCms.getOpenProfile(BytesIO(source_profile))
            if profile.profile.xcolor_space.strip() != "RGB" or image.mode not in {"RGB", "RGBA", "P"}:
                raise ValueError("Pagination requires an RGB color profile")
        if "A" in image.getbands() or "transparency" in image.info:
            with image.convert("RGBA") as rgba:
                rgb = Image.new("RGB", rgba.size, "white")
                rgb.paste(rgba, mask=rgba.getchannel("A"))
        else:
            rgb = image.convert("RGB")
    return rgb, source_profile


def occupied_rows(image):
    """Use only full-width near-white bands as candidate cuts, preserving colored areas."""
    width, height = image.size
    occupied = np.empty(height, dtype=np.bool_)
    tile = max(1, min(512, 2_000_000 // width))
    for top in range(0, height, tile):
        bottom = min(height, top + tile)
        with image.crop((0, top, width, bottom)) as part:
            occupied[top:bottom] = np.asarray(part).min(axis=(1, 2)) < 246
    edges = np.flatnonzero(np.diff(occupied, prepend=False, append=False))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


def extract_full_page_image(page, operations):
    """Accept one opaque, uniformly scaled 8-bit device RGB/gray image."""
    # ReportLab writes an identity transform and an empty text block before the image.
    if (len(operations) == 9
            and [op for _, op, _ in operations[:5]] == [b"cm", b"BT", b"Tf", b"TL", b"ET"]
            and list(operations[0][0]) == [1, 0, 0, 1, 0, 0]):
        operations = operations[5:]
    if [op for _, op, _ in operations] != [b"q", b"cm", b"Do", b"Q"]:
        return None
    _, (matrix, _, _), (names, _, _), _ = operations
    if len(matrix) != 6 or len(names) != 1:
        return None
    if tuple(page.cropbox) != tuple(page.mediabox):
        return None
    a, b, c, d, e, f = matrix
    box = page.mediabox
    if b != 0 or c != 0 or not all(math.isclose(p, q, rel_tol=1e-7, abs_tol=0.001)
                                  for p, q in zip((a, d, e, f), (box.width, box.height, box.left, box.bottom))):
        return None
    resources = page.get("/Resources")
    objects = resources.get_object().get("/XObject") if resources else None
    images = objects.get_object() if objects else {}
    if len(images) != 1 or names[0] not in images:
        return None
    source = images[names[0]]
    if source.get("/Subtype") != "/Image" or source.get("/BitsPerComponent") != 8:
        return None
    if any(key in source for key in ("/Mask", "/SMask", "/SMaskInData", "/ImageMask", "/Decode", "/DecodeParms",
                                     "/OC", "/Intent", "/Interpolate", "/Alternates", "/OPI")):
        return None
    colors = source.get("/ColorSpace")
    if colors not in ("/DeviceRGB", "/DeviceGray"):
        return None
    width, height = source.get("/Width"), source.get("/Height")
    _check_pixels(width, height)
    if not math.isclose(a / d, width / height, rel_tol=1e-5):
        return None
    mode = "RGB" if colors == "/DeviceRGB" else "L"
    encoding = source.get("/Filter")
    payload = source._data
    expected = width * height * len(mode)
    if encoding in (["/ASCII85Decode", "/FlateDecode"], ["/ASCII85Decode", "/DCTDecode"]):
        if len(payload) + 4 * payload.count(b"z") > expected + 1024 * 1024:
            raise PaginationLimitError("ascii85_image_byte_budget")
        payload = base64.a85decode(payload, adobe=True)
        encoding = encoding[1]
    elif isinstance(encoding, list) and len(encoding) == 1:
        encoding = encoding[0].get_object()
    if encoding == "/DCTDecode":
        with Image.open(BytesIO(payload)) as jpeg:
            if (jpeg.format != "JPEG" or jpeg.size != (width, height) or jpeg.mode != mode
                    or jpeg.info.get("icc_profile") or jpeg.getexif().get(274, 1) != 1):
                return None
            image = jpeg.convert("RGB")
    elif encoding in (None, "/FlateDecode"):
        pixels = _inflate(payload, expected) if encoding else payload
        if len(pixels) != expected:
            raise ValueError("PDF image length does not match its dimensions")
        with Image.frombytes(mode, (width, height), pixels) as decoded:
            image = decoded.convert("RGB")
    else:
        return None
    rotation = int(page.get("/Rotate", 0)) % 360
    if rotation:
        operation = {90: Image.Transpose.ROTATE_270, 180: Image.Transpose.ROTATE_180,
                     270: Image.Transpose.ROTATE_90}[rotation]
        with image:
            return image.transpose(operation)
    return image


def image_color_space(writer, profile=None):
    if profile is None:
        return NameObject("/DeviceRGB")
    icc = DecodedStreamObject()
    icc.set_data(profile)
    icc[NameObject("/N")] = NumberObject(3)
    icc[NameObject("/Alternate")] = NameObject("/DeviceRGB")
    return ArrayObject([NameObject("/ICCBased"), writer._add_object(icc.flate_encode())])


def write_image_page(writer, image, start, end, width_pt, height_pt, color_space):
    with image.crop((0, start, image.width, end)) as part:
        payload = zlib.compress(part.tobytes(), level=1)
    write_encoded_image_page(writer, payload, image.width, end - start, width_pt, height_pt, color_space)


def write_encoded_image_page(writer, payload, width_px, height_px, width_pt, height_pt, color_space):
    page = writer.add_blank_page(width_pt, height_pt)
    stream = StreamObject()
    stream._data = payload
    stream.update({
        NameObject("/Type"): NameObject("/XObject"), NameObject("/Subtype"): NameObject("/Image"),
        NameObject("/Width"): NumberObject(width_px), NameObject("/Height"): NumberObject(height_px),
        NameObject("/BitsPerComponent"): NumberObject(8), NameObject("/ColorSpace"): color_space,
        NameObject("/Filter"): NameObject("/FlateDecode"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/XObject"): DictionaryObject({NameObject("/image"): writer._add_object(stream)}),
    })
    instructions = DecodedStreamObject()
    instructions.set_data(f"q\n{width_pt:.10f} 0 0 {height_pt:.10f} 0 0 cm\n/image Do\nQ\n".encode())
    page[NameObject("/Contents")] = writer._add_object(instructions)
