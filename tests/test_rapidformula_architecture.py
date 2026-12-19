import os
from pathlib import Path

import onnx
import pytest

from rapid_doc.model.common.registry import model_directory

from rapid_doc.model.formula.rapid_formula_self.inference_engine.onnxruntime.rapidformula import (
    IDENTITY,
    is_supported,
    load_supported,
    set_metadata,
)


def test_labels_alone_never_enable_decoder(tmp_path):
    model = onnx.ModelProto()
    onnx.helper.set_model_props(model, IDENTITY)
    path = tmp_path / "rapid_formula_m.onnx"
    onnx.save(model, path)
    assert load_supported(path) is None
    with pytest.raises(ValueError):
        set_metadata(model)


def test_training_revision_and_incompatible_graph(tmp_path):
    path = Path(os.getenv("RAPID_DOC_TEST_FORMULA_MODEL",
                          model_directory() / "rapid_formula_m.onnx"))
    if not path.exists():
        pytest.skip("Requires the RapidFormula-M ONNX export")
    model = load_supported(path)
    assert model is not None
    vocab = next(p.value for p in model.metadata_props if p.key == "character")
    set_metadata(model, "2.1.0-finetuned")
    model.graph.name = "custom-export"
    renamed = tmp_path / "revision.onnx"
    onnx.save(model, renamed)
    assert renamed.stat().st_size != path.stat().st_size
    assert load_supported(renamed) is not None
    assert next(p.value for p in model.metadata_props if p.key == "character") == vocab
    for field in model.metadata_props:
        if field.key in IDENTITY:
            field.value = "unsupported"
            assert not is_supported(model)
            field.value = IDENTITY[field.key]
    matrix = next(t for t in model.graph.initializer if t.name == "step_onnx::MatMul_673_half")
    matrix.dims[:] = [2048, 512]
    assert not is_supported(model)
    matrix.dims[:] = [512, 2048]
    assert is_supported(model)
    model.metadata_props.add(key="architecture_version", value="1")
    assert not is_supported(model)
    model.ClearField("metadata_props")
    assert not is_supported(model)
