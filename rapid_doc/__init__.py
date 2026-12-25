# Copyright (c) Opendatalab. All rights reserved.

from importlib import import_module
from typing import TYPE_CHECKING

from rapid_doc.version import __version__

_MODELS = ["RapidLayout", "RapidOCR", "RapidTable", "RapidFormula", "RapidSeal", "RapidOrientation", "ModelResult"]
_MODEL_TYPES = {
    "LayoutModelType": ("rapid_doc.model.layout.rapid_layout_self.utils.typings", "ModelType"),
    "FormulaModelType": ("rapid_doc.model.formula.rapid_formula_self.utils.typings", "ModelType"),
    "TableModelType": ("rapid_doc.model.table.rapid_table_self.utils.typings", "ModelType"),
    "EngineType": ("rapid_doc.model.common.session", "EngineType"),
}
__all__ = (
    _MODELS
    + list(_MODEL_TYPES)
    + ["RapidDoc", "RapidDocOutput", "prepare_image_pdf", "prepare_long_page_pdf", "__version__"]
)

if TYPE_CHECKING:
    from rapid_doc.main import RapidDoc as RapidDoc, RapidDocOutput as RapidDocOutput
    from rapid_doc.model.common.session import EngineType as EngineType
    from rapid_doc.model.formula.rapid_formula_self.utils.typings import ModelType as FormulaModelType
    from rapid_doc.model.layout.rapid_layout_self.utils.typings import ModelType as LayoutModelType
    from rapid_doc.model.sdk import (
        ModelResult as ModelResult,
        RapidFormula as RapidFormula,
        RapidLayout as RapidLayout,
        RapidOCR as RapidOCR,
        RapidOrientation as RapidOrientation,
        RapidSeal as RapidSeal,
        RapidTable as RapidTable,
    )
    from rapid_doc.model.table.rapid_table_self.utils.typings import ModelType as TableModelType
    from rapid_doc.pdf_pagination import (
        prepare_image_pdf as prepare_image_pdf,
        prepare_long_page_pdf as prepare_long_page_pdf,
    )


def __getattr__(name):
    # Parsing primitives and package metadata must not eagerly load ML engines.
    if name in _MODELS:
        from .model import sdk
        globals()[name] = getattr(sdk, name)
        return globals()[name]
    if name in _MODEL_TYPES:
        module_name, attr_name = _MODEL_TYPES[name]
        value = getattr(import_module(module_name), attr_name)
        globals()[name] = value
        return value
    if name in {"prepare_image_pdf", "prepare_long_page_pdf"}:
        from rapid_doc.pdf_pagination import prepare_image_pdf, prepare_long_page_pdf
        globals().update(prepare_image_pdf=prepare_image_pdf, prepare_long_page_pdf=prepare_long_page_pdf)
        return globals()[name]
    if name in {"RapidDoc", "RapidDocOutput"}:
        from rapid_doc.main import RapidDoc, RapidDocOutput
        globals().update(RapidDoc=RapidDoc, RapidDocOutput=RapidDocOutput)
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
