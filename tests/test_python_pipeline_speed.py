from io import BytesIO
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest
from rapid_doc.model.ocr.runtime.ch_ppocr_det.utils import DetPreProcess
from reportlab.pdfgen.canvas import Canvas

from rapid_doc.cli.common import convert_pdf_bytes_to_bytes_by_pypdfium2
from rapid_doc.model.ocr.runtime.ch_ppocr_det.utils import _LookupDetPreProcess
from rapid_doc.utils import model_utils
from rapid_doc.utils.cut_image import cut_image_batch


@pytest.mark.parametrize("mean", [None, [0.485, 0.456, 0.406]])
def test_all_detector_byte_values(mean):
    data = np.arange(256, dtype=np.uint8).reshape(16, 16)
    image = np.stack([data, data.T, 255 - data], axis=-1)
    kwargs = dict(mean=mean, std=[0.229, 0.224, 0.225])
    expected = DetPreProcess(**kwargs).normalize(image).astype(np.float32)
    np.testing.assert_array_equal(_LookupDetPreProcess(**kwargs).normalize(image), expected)


def test_pdf_whole_and_subset_preserve_mapping():
    out = BytesIO()
    canvas = Canvas(out)
    for text in ["one", "two"]:
        canvas.drawString(10, 10, text)
        canvas.showPage()
    canvas.save()
    pdf = out.getvalue()
    source = {"pdf_bytes": pdf, "page_strategies": ("ocr", "text")}
    assert convert_pdf_bytes_to_bytes_by_pypdfium2(source)["pdf_bytes"] is pdf
    sliced = convert_pdf_bytes_to_bytes_by_pypdfium2(source, 1, 1)
    assert sliced["page_strategies"] == ("text",)
    assert sliced["pdf_bytes"] != pdf


def test_cleanup_interval_and_low_vram(monkeypatch):
    clean = Mock()
    monkeypatch.delenv("MINERU_DONOT_CLEAN_MEM", raising=False)
    monkeypatch.setattr(model_utils, "clean_memory", clean)
    monkeypatch.setattr(model_utils, "_pages_since_cleanup", 0)
    monkeypatch.setattr(model_utils, "get_vram", lambda _: 24)
    model_utils.clean_batch_memory("cuda", 15)
    clean.assert_not_called()
    model_utils.clean_batch_memory("cuda", 1)
    clean.assert_called_once_with("cuda")
    monkeypatch.setattr(model_utils, "get_vram", lambda _: 8)
    model_utils.clean_batch_memory("cuda", 1)
    assert clean.call_count == 2


def test_crop_bytes_and_write_order():
    page = Image.new("RGB", (40, 40), "blue")
    spans = [{"type": "table", "bbox": [i, i, i + 10, i + 12]} for i in range(5)]
    serial, parallel = Mock(), Mock()
    for span in spans:
        cut_image_batch([span], [], False, 0.9, page, "digest", 0, serial, 1)
    cut_image_batch(spans, [], False, 0.9, page, "digest", 0, parallel, 1)
    assert parallel.write.call_count == len(spans)
    assert parallel.write.call_args_list == serial.write.call_args_list


def test_table_fill_names_match_rust_and_ignore_placeholder_ids():
    from rapid_doc.utils.pdf_image_tools import CategoryId, save_table_fill_image
    from rapid_doc.utils.hash_utils import str_sha256

    image = Image.new("RGB", (4, 4), "blue")
    expected = str_sha256("table_fill/ABC_7_1_2_5_6") + ".png"
    for placeholder in ("first-token", "second-token"):
        writer = Mock(_parent_dir="images")
        table = {"category_id": CategoryId.TableBody, "html": f"<td>{placeholder}</td>"}
        fill = dict(uuid=placeholder, pil_image=image, bbox=[1.2, 2, 5, 6])
        save_table_fill_image([table], [fill], "ABC", 7, writer)
        writer.write.assert_called_once()
        filename, data = writer.write.call_args.args
        assert filename == expected
        assert table["html"] == f'<td><img src="images/{expected}" alt="Image" /></td>'
        assert Image.open(BytesIO(data)).tobytes() == image.tobytes()


def test_memory_cleanup_honors_threshold_and_opt_out(monkeypatch):
    clean = Mock()
    monkeypatch.setattr(model_utils, "clean_memory", clean)
    monkeypatch.setattr(model_utils, "_pages_since_cleanup", 0)
    monkeypatch.setenv("MINERU_VIRTUAL_VRAM_SIZE", "10")
    monkeypatch.setenv("MINERU_VRAM_THRESHOLD", "12")
    monkeypatch.setenv("MINERU_DONOT_CLEAN_MEM", "1")
    model_utils.clean_batch_memory("cuda", 16)
    clean.assert_not_called()
    monkeypatch.delenv("MINERU_DONOT_CLEAN_MEM")
    model_utils.clean_batch_memory("cuda", 16)
    clean.assert_called_once_with("cuda")


def test_s3_reader_and_writer_use_the_same_client_options(monkeypatch):
    from rapid_doc.data.io import s3

    sdk, config = Mock(), Mock()
    monkeypatch.setattr(s3, "_load_s3_client_dependencies", lambda: (sdk, config))
    reader, writer = [cls("bucket", "key", "secret", "https://example.invalid", "path")
                      for cls in (s3.S3Reader, s3.S3Writer)]
    assert sdk.client.call_count == 2
    assert sdk.client.call_args_list[0] == sdk.client.call_args_list[1]
    assert config.call_args.kwargs["s3"]["addressing_style"] == "path"
    sdk.client.return_value.get_object.return_value = {"Body": BytesIO(b"data")}
    assert reader.read("doc") == b"data"
    writer.write("doc", b"data")
    sdk.client.return_value.put_object.assert_called_once_with(Bucket="bucket", Key="doc", Body=b"data")
