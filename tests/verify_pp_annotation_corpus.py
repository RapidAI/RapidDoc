"""Run explicitly with pytest and local PP-DocLayoutV3/V4 weights."""

import os
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
import pytest

from rapid_doc.backend.pipeline.pipeline_magic_model import MagicModel
from rapid_doc.model.docvortex_adapter import sampled_text_centers, text_coverage
from rapid_doc.model.layout.rapid_layout import ModelType, RapidLayoutModel
from rapid_doc.utils.pdf_image_tools import pdf_page_to_image
from rapid_doc.utils.pdf_text_tool import get_page


def _page(filename):
    with pdfium.PdfDocument(Path(__file__).resolve().parents[1] / "demo" / "pdfs" / filename) as doc:
        page = doc[1]
        try:
            data = pdf_page_to_image(page)
            with data["img_pil"] as image:
                return np.array(image.convert("RGB")), data["scale"], get_page(page)
        finally:
            page.close()


@pytest.fixture(params=[ModelType.PP_DOCLAYOUTV3, ModelType.PP_DOCLAYOUTV4])
def layout_config(request):
    config = dict(model_type=request.param)
    if request.param == ModelType.PP_DOCLAYOUTV4 and os.getenv("RAPIDDOC_TEST_V4_MODEL"):
        config["model_dir_or_path"] = os.environ["RAPIDDOC_TEST_V4_MODEL"]
    return config


def test_six_report_titles_stay_in_their_columns(layout_config):
    image, scale, _ = _page("示例7-研究报告.pdf")
    model = RapidLayoutModel(dict(layout_config, docvortex_mode="off"))
    groups = MagicModel({"layout_dets": model.predict(image)}, scale).get_imgs()
    assert len(groups) == 6
    for group in groups:
        title, = group["image_caption_list"]
        x, _, r, bottom = title["bbox"]
        left, top, right, _ = group["image_body"]["bbox"]
        assert bottom <= top
        assert min(right, r) - max(left, x) >= 0.8 * (r - x)


def test_pp_recovers_deliberately_incomplete_prose(layout_config):
    image, _, page = _page("示例1-论文模板.pdf")
    h, w = image.shape[:2]
    centers = sampled_text_centers(page, w, h)
    assert centers
    page["_docvortex_layout"] = [dict(type="text", bbox=[0, 0, 0.36, 1], content="x" * 200)]
    model = RapidLayoutModel(dict(layout_config, docvortex_mode="rule", docvortex_min_text_coverage=0.9))
    result, = model.batch_predict([image], 1, [page])
    assert text_coverage(result, centers) >= 0.9
