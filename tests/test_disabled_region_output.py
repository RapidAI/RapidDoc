from io import BytesIO
from types import SimpleNamespace

import pytest
from reportlab.pdfgen.canvas import Canvas

from rapid_doc import RapidDoc
from rapid_doc.backend.pipeline import batch_analyze, pipeline_analyze
from rapid_doc.backend.pipeline.batch_analyze import BatchAnalyze, ModelType
from rapid_doc.utils.enum_class import CategoryId


def document(monkeypatch, *, empty=False):
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(300, 300))
    canvas.rect(30, 170, 240, 100)
    if not empty:
        canvas.drawString(40, 240, "A & B")
        canvas.drawString(160, 240, "42")
        canvas.drawString(40, 195, "second row")
        canvas.drawString(80, 80, "x < y")
    canvas.save()

    def predict(images, *args, **kwargs):
        scale = images[0].shape[0] / 300
        def region(category, label, top, order):
            return dict(category_id=category, original_label=label, original_order=order,
                        score=.99, poly=[round(v * scale) for v in
                                         (30, top, 270, top, 270, top+100, 30, top+100)])
        return [[region(CategoryId.TableBody, "table", 30, 0),
                 region(CategoryId.InterlineEquation_YOLO, "display_formula", 160, 1)]]

    layout = SimpleNamespace(model_type=ModelType.PP_DOCLAYOUTV4, docvortex_mode="off", batch_predict=predict)
    model = SimpleNamespace(layout_model=layout, device="cpu", ocr_model=None)
    monkeypatch.setattr(pipeline_analyze.ModelSingleton, "get_model", lambda *a, **kw: model)
    return stream.getvalue()


@pytest.mark.parametrize("table,formula", [(None, None), ("image", "both"), ("both", "text"),
                                           ("text", "image")])
def test_disabled_output(monkeypatch, table, formula):
    def unexpected(*args):
        pytest.fail("native text or image mode should not need OCR")

    monkeypatch.setattr(batch_analyze, "_run_ocr_det_batch",
                        lambda pages, *args: unexpected() if any(p["ocr_res_list"] for p in pages) else None)
    result = RapidDoc(parse_method="txt", table_enable=False, formula_enable=False,
                      table_config={"disabled_mode": table} if table else {},
                      formula_config={"disabled_mode": formula} if formula else {})(document(monkeypatch))
    assert len(result.content_list_json) == 2
    for item, mode, kind, text in zip(result.content_list_json, (table, formula),
                                     ("table", "equation"), ("A & B", "x < y")):
        if mode != "image":
            assert item["type"] == "text" and item["original_type"] == kind
            assert text in item["text"]
            if kind == "table":
                assert "42" in item["text"] and "second row" in item["text"]
        else:
            assert item["type"] == kind and "text" not in item
        assert bool(item.get("img_path")) == (mode in ("image", "both"))
    assert result.markdown.count("![](") == len(result.images) == sum(
        mode in ("image", "both") for mode in (table, formula))


@pytest.mark.parametrize("ocr_text,images", [("  ", 2), ("\x12\uf8f1\ufffd", 2), ("sample", 0)])
def test_empty_native_regions_try_ocr_then_image(monkeypatch, ocr_text, images):
    def detect(pages, *args):
        for page in pages:
            for region in page["ocr_res_list"]:
                page["layout_res"].append(dict(category_id=CategoryId.OcrText, text=ocr_text,
                                               poly=region["poly"]))

    monkeypatch.setattr(batch_analyze, "_run_ocr_det_batch", detect)
    result = RapidDoc(parse_method="txt", table_enable=False, formula_enable=False)(
        document(monkeypatch, empty=True))
    assert result.markdown.count("sample") == 2 - images
    assert result.markdown.count("![](") == len(result.images) == images


def test_invalid_disabled_mode():
    with pytest.raises(ValueError, match="disabled_mode"):
        BatchAnalyze(None, 1, False, False, formula_config={"disabled_mode": "unknown"})
