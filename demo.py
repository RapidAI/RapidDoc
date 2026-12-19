"""单文件解析。将 source 换成自己的 PDF、图片或 Office 文件。"""
from pathlib import Path

from rapid_doc import RapidDoc


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    source = root / "demo/pdfs/示例1-论文模板.pdf"

    engine = RapidDoc()
    result = engine(source, output_dir=root / "output", f_draw_layout_bbox=True, f_draw_span_bbox=True, f_dump_orig_pdf=True)
    # print(result.markdown)
