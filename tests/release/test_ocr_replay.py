import io
import json
import sys
from types import SimpleNamespace

import pytest
from PIL import Image

from scripts.bench import ocr_replay


def test_replay_order_and_exact_confidence(tmp_path, monkeypatch):
    for number in (10, 2):
        folder = tmp_path / f"call-{number}"
        folder.mkdir()
        (folder / "plan.json").write_text('{"sizes":[[1,1]]}', encoding="utf-8")
        (folder / "crop-0.bgr").write_bytes(bytes([number, 1, 0]))
    model = tmp_path / "rec.onnx"
    model.write_bytes(b"model")
    seen = []

    class Session:
        device = "cpu"
        confidence = 1.0

        def recognize_batch_png(self, crops, batch_size):
            assert batch_size == 6
            with Image.open(io.BytesIO(crops[0])) as image:
                seen.append(image.getpixel((0, 0)))
            return [{"text": "same", "confidence": self.confidence}]

    module = SimpleNamespace(OnnxSession=lambda *args, **kwargs: Session())
    monkeypatch.setitem(sys.modules, "rapid_doc_rust._diagnostics", module)
    argv = ["replay", "ort", str(model), str(tmp_path), "--runs", "1", "--output"]
    report = tmp_path / "old.json"
    monkeypatch.setattr(sys, "argv", argv + [str(report)])
    ocr_replay.main()
    assert seen == [(0, 1, 2), (0, 1, 10)] * 2
    assert len(json.loads(report.read_text())["seconds"]) == 1

    candidate = tmp_path / "new.json"
    monkeypatch.setattr(sys, "argv", argv + [str(candidate), "--baseline", str(report)])
    Session.confidence = 0.99999
    with pytest.raises(SystemExit, match="Recognition differs"):
        ocr_replay.main()
    assert not candidate.exists()
    model.write_bytes(b"changed")
    with pytest.raises(SystemExit, match="2"):
        ocr_replay.main()
