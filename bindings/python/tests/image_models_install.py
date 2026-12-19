"""Offline smoke test for an installed native SDK. No weights or ORT needed."""

from io import BytesIO
import sys
from unittest.mock import patch

from PIL import Image
import rapid_doc_rust as sdk


def main():
    assert "rapid_doc_rust._models" not in sys.modules
    models = [
        sdk.RapidLayout,
        sdk.RapidOCR,
        sdk.RapidTable,
        sdk.RapidFormula,
        sdk.RapidSeal,
        sdk.RapidOrientation,
    ]
    from rapid_doc_rust import _models

    image = Image.new("RGB", (3, 2), (10, 20, 30))
    png = _models._png(image)
    assert Image.open(BytesIO(png)).getpixel((0, 0)) == (10, 20, 30)
    assert _models._png(png) is png
    with patch.object(_models, "ImageEngine") as engine:
        engine.return_value.predict.return_value = []
        for cls in models:
            assert cls(device="cpu")([]) == []
        data = engine.return_value.predict.return_value = [engine.return_value]
        data[0].to_json.return_value = '{"task":"ocr","txts":["hello"]}'
        ocr = sdk.RapidOCR(device="cpu")
        assert ocr(png).txts == ["hello"]
        engine.return_value.predict.assert_called_with([png], True, False)
        assert len(ocr([image], reading_order=False, merge_fragments=True)) == 1
        engine.return_value.predict.assert_called_with([png], False, True)


if __name__ == "__main__":
    main()
