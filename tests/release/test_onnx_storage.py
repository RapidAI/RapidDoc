import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.bench import rust_providers


def test_tune_requires_clear_gain_and_rejects_failed_trials(tmp_path, monkeypatch):
    assert rust_providers.select_trial({"default": 10, "other": 9.6}) == "default"
    assert rust_providers.select_trial({"default": 10, "other": 9.5}) == "other"
    out = tmp_path / "tune"

    def fake_run(cmd, **kwargs):
        assert cmd[cmd.index("--check-pdfs") + 1] == "guard.pdf"
        report = Path(cmd[cmd.index("--output") + 1])
        assert ("--cpu-spinning" in cmd) == report.stem.endswith("-spin")
        if report.stem == "batch8":
            return SimpleNamespace(returncode=1)
        if report.stem == "batch4":
            assert cmd[cmd.index("--baseline") + 1] == str(out / "default.json")
        seconds = [100, 5, 7] if report.stem == "batch4" else [1, 10, 10]
        data = {
            "config": {"preset": report.stem},
            "runs": [[{"seconds": s}, {"seconds": 500}] for s in seconds],
        }
        report.write_text(json.dumps(data), encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(rust_providers.subprocess, "run", fake_run)
    argv = ["bench", "cuda", "page.pdf", "--check-pdfs", "guard.pdf",
            "--models", str(tmp_path), "--tune", str(out)]
    monkeypatch.setattr(sys, "argv", argv + ["--compact-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        rust_providers.main()
    assert not out.exists()
    monkeypatch.setattr(sys, "argv", argv)
    rust_providers.main()
    selection = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    assert selection["median_seconds"] == {"default": 10, "batch4": 6}
    assert "batch8" in selection["rejected"]
    assert json.loads((out / "config.json").read_text(encoding="utf-8")) == {"preset": "batch4"}
    threads = tmp_path / "threads"
    monkeypatch.setattr(sys, "argv", argv[:-1] + [str(threads), "--threads-only"])
    rust_providers.main()
    result = json.loads((threads / "selection.json").read_text(encoding="utf-8"))
    assert set(result["median_seconds"]) == {"default", "threads4"}
    assert result["selected"] == "default"
    grid = tmp_path / "grid"
    monkeypatch.setattr(sys, "argv", argv[:-1] + [str(grid), "--thread-grid", "2", "4", "6"])
    rust_providers.main()
    result = json.loads((grid / "selection.json").read_text(encoding="utf-8"))
    assert set(result["median_seconds"]) == {"default", "threads2", "threads4", "threads6"}
    spin = tmp_path / "spin"
    spin_args = argv[:-1] + [str(spin), "--thread-grid", "6", "--tune-spinning"]
    monkeypatch.setattr(sys, "argv", spin_args)
    with pytest.raises(SystemExit):
        rust_providers.main()
    assert not spin.exists()
    monkeypatch.setattr(sys, "argv", ["bench", "cpu", *spin_args[2:]])
    rust_providers.main()
    result = json.loads((spin / "selection.json").read_text(encoding="utf-8"))
    assert set(result["median_seconds"]) == {
        "default", "threads6", "default-spin", "threads6-spin"
    }
    assert result["selected"] == "default"


def test_mixed_policy_keeps_sensitive_tensors():
    pytest.importorskip("onnx")
    import numpy as np
    from onnx import numpy_helper
    from scripts.bench.onnx_storage_candidate import PREFIXES, narrow

    for key, converted, retained in [
        ("pp_formulanet_plus_m", "linear_231.w_0", "conv2d_78.w_0"),
        ("pp_doclayoutv4", "conv2d_78.w_0", "linear_231.w_0"),
    ]:
        values = np.ones(1024, dtype=np.float32)
        assert narrow(numpy_helper.from_array(values, converted), PREFIXES[key])
        assert not narrow(numpy_helper.from_array(values, retained), PREFIXES[key])
        assert not narrow(numpy_helper.from_array(values[:8], converted), PREFIXES[key])


@pytest.mark.parametrize("axis", [0, 1])
def test_formula_vocab_preserves_shape_and_token_scales(axis):
    onnx = pytest.importorskip("onnx")
    np = pytest.importorskip("numpy")
    from onnx.reference import ReferenceEvaluator
    from scripts.bench.onnx_storage_candidate import pack_vocab

    rows = np.array([[0.12345, 2], [0, 0], [-127, 35], [0.5, -0.031]], dtype=np.float32)
    weights = rows if axis == 0 else rows.T
    output = onnx.helper.make_tensor_value_info("w", onnx.TensorProto.FLOAT, weights.shape)
    graph = onnx.helper.make_graph([], "vocab", [], [output])
    graph.node.extend(pack_vocab(graph, "w", weights, axis, keep=1))
    model = onnx.helper.make_model(graph)
    onnx.checker.check_model(model)
    result, = ReferenceEvaluator(model).run(None, {})
    assert result.shape == weights.shape
    restored = result if axis == 0 else result.T
    np.testing.assert_array_equal(restored[0], rows[0].astype(np.float16))
    np.testing.assert_array_equal(restored[1:3], rows[1:3])
    np.testing.assert_allclose(restored[3], rows[3], atol=0.5 / 254)


def test_formula_vocab_rejects_unknown_source(tmp_path):
    pytest.importorskip("onnx")
    from scripts.bench.onnx_storage_candidate import save_candidate

    source = tmp_path / "unknown.onnx"
    source.write_bytes(b"other model")
    output = tmp_path / "candidate.onnx"
    with pytest.raises(ValueError, match="FormulaNet"):
        save_candidate(source, output, formula_vocab=True)
    assert not output.exists()


def test_export_requires_matching_pages(tmp_path, monkeypatch):
    for name in ("pp_formulanet_plus_m.onnx", "pp_doclayoutv4.onnx"):
        (tmp_path / name).touch()
    monkeypatch.setenv("RAPID_DOC_DEVICE_MODE", "cpu")
    monkeypatch.setenv("RAPID_MODELS_DIR", str(tmp_path))
    reference = tmp_path / "ref.json"
    output = tmp_path / "report.json"
    config = tmp_path / "config.json"
    argv = ["bench", "cpu", "sample.pdf", "--models", str(tmp_path), "--output"]
    results = iter(["ok", "ok", "ok", "different", "ok", "ok"])

    def mock_engine(**kwargs):
        return lambda *args, **opts: SimpleNamespace(markdown=next(results))

    monkeypatch.setitem(sys.modules, "rapid_doc_rust", SimpleNamespace(RapidDoc=mock_engine))
    monkeypatch.setattr(sys, "argv", argv + [str(reference)])
    rust_providers.main()
    monkeypatch.setattr(sys, "argv", argv + [
        str(output), "--baseline", str(reference), "--export-config", str(config),
        "--threads", "4", "--formula-batch", "8", "--no-cpu-spinning",
    ])
    with pytest.raises(SystemExit, match="differs"):
        rust_providers.main()
    assert json.loads(output.read_text(encoding="utf-8"))["mismatches"] == [
        {"pass": 2, "index": 0, "pdf": "sample.pdf"}
    ]
    assert not config.exists()
    rust_providers.main()
    args = json.loads(config.read_text(encoding="utf-8"))
    assert args["formula_config"]["batch_num"] == 8
    assert args["cpu_spinning"] is False
    assert args["ocr_config"]["engine_cfg"]["intra_op_num_threads"] == 4
