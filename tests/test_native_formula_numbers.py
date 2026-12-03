from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from pypdfium2 import PdfDocument

from rapid_doc.backend.pipeline.batch_analyze import BatchAnalyze
from rapid_doc.backend.pipeline.native_formula_number import mask_native_formula_number
from rapid_doc.model.docvortex_adapter import analyze_docvortex_layout, convert_docvortex_layout
from rapid_doc.utils.pdf_reader import page_to_image
from rapid_doc.utils.pdf_text_tool import get_page


def test_real_display_crops_remove_right_numbers_and_preserve_formula_geometry():
    path = Path(__file__).resolve().parents[1] / "demo" / "pdfs" / "demo2.pdf"
    blocks = analyze_docvortex_layout(path.read_bytes())[2]
    with PdfDocument(path) as document:
        page = document[2]
        try:
            source = get_page(page)
            image, scale = page_to_image(page)
        finally:
            page.close()
    pixels = np.array(image)
    source["_docvortex_layout"] = blocks
    layout = convert_docvortex_layout(blocks, image.width, image.height)
    formula_poly = [item["poly"] for item in layout if item.get("native_display_formula")]
    analyzer = BatchAnalyze(None, 1, True, False)
    _, _, crops = analyzer._collect_detection_regions([layout], [pixels], [(image, scale, False, "en", source)])

    assert [crop["formula_tag"] for crop in crops] == list("456789")
    assert [crop["formula_res"]["poly"] for crop in crops] == formula_poly
    first = crops[0]
    clipped = first["formula_img"].shape[0]
    original = first["unmasked_formula_img"]
    assert clipped < original.shape[0]
    assert np.array_equal(first["formula_img"][:, :original.shape[1] // 2], original[:clipped, :original.shape[1] // 2])
    piecewise = crops[3]
    before = piecewise["unmasked_formula_img"]
    after = piecewise["formula_img"]
    changed = np.any(before != after, axis=2)
    assert changed.any() and np.all(after[changed] == 255)
    assert not changed[: before.shape[0] // 2].any()


def test_left_number_is_masked_only_when_separate_from_formula_ink():
    image = np.full((50, 120, 3), 255, dtype=np.uint8)
    image[12:24, 3:23] = 0
    image[10:38, 55:95] = 0
    numbers = [("15.19", (2, 10, 24, 26))]
    crop_box = (0, 0, 120, 50)

    masked, tag = mask_native_formula_number(image, crop_box, numbers)
    assert tag == "15.19"
    assert np.all(masked[:, :25] == 255)
    assert np.array_equal(masked[:, 25:], image[:, 25:])
    image[18, 25:55] = 0
    unchanged, tag = mask_native_formula_number(image, crop_box, numbers)
    assert tag is None and unchanged is image


def test_recognition_attaches_number_and_retries_empty_masked_result():
    original = np.zeros((1, 1, 3), dtype=np.uint8)
    masked = np.ones_like(original)
    tagged, retried = {}, {}
    analyzer = BatchAnalyze(None, 1, True, False)
    predict = Mock(side_effect=[[r"\[x=1\]", ""], [r"y=2\tag{5}"]])
    analyzer.model = SimpleNamespace(formula_model=SimpleNamespace(batch_predict=predict))
    analyzer._run_formula_recognition([
        dict(formula_res=tagged, formula_img=masked, formula_tag="4", unmasked_formula_img=original),
        dict(formula_res=retried, formula_img=masked, formula_tag="5", unmasked_formula_img=original),
    ])

    assert tagged["latex"] == r"x=1\tag{4}"
    assert retried["latex"] == r"y=2\tag{5}"
    assert predict.call_args.args[0][0] is original
