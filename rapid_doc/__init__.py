# Copyright (c) Opendatalab. All rights reserved.

from rapid_doc.version import __version__

_MODELS = ["RapidLayout", "RapidOCR", "RapidTable", "RapidFormula", "RapidSeal", "RapidOrientation", "ModelResult"]
__all__ = _MODELS + ["RapidDoc", "RapidDocOutput", "prepare_image_pdf", "prepare_long_page_pdf", "__version__"]


def __getattr__(name):
    # Parsing primitives and package metadata must not eagerly load ML engines.
    if name in _MODELS:
        from .model import sdk
        globals()[name] = getattr(sdk, name)
        return globals()[name]
    if name in {"prepare_image_pdf", "prepare_long_page_pdf"}:
        from rapid_doc.pdf_pagination import prepare_image_pdf, prepare_long_page_pdf
        globals().update(prepare_image_pdf=prepare_image_pdf, prepare_long_page_pdf=prepare_long_page_pdf)
        return globals()[name]
    if name in {"RapidDoc", "RapidDocOutput"}:
        from rapid_doc.main import RapidDoc, RapidDocOutput
        globals().update(RapidDoc=RapidDoc, RapidDocOutput=RapidDocOutput)
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
