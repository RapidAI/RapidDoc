"""PDF 原生子资源关闭，保持原生提取算法与资源语义。"""

from __future__ import annotations

import logging

import pypdfium2 as pdfium

_STANDARD_TO_PIL = pdfium.PdfBitmap.to_pil

logger = logging.getLogger("rapid_doc._vendor.docvortex_core.document.pdf._document")


def _try_close(obj: object) -> None:
    """尽力关闭原生子资源，清理失败不得覆盖原有解析异常。"""
    if callable(close := getattr(obj, "close", None)):
        try:
            close()
        except Exception:
            pass


def _owned_image(bitmap):
    """Detach borrowed pixel views before the native buffer is released."""
    convert = bitmap.to_pil
    view = convert()
    # Pillow already copied the bytes for these BGR conversions.
    if (type(bitmap) is pdfium.PdfBitmap and getattr(convert, "__func__", None) is _STANDARD_TO_PIL
            and bitmap.mode in {"BGR", "BGRA", "BGRX"}):
        return view
    with view:
        return view.copy()


def _close_foreign_bitmap(bitmap):
    # FPDFImageObj_GetBitmap transfers ownership to the caller.
    if getattr(bitmap, "warn_on_close", False):
        bitmap.warn_on_close = False
    bitmap.close()
