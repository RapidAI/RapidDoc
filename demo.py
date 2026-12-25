"""单文件解析。使用 --batch 对多个示例文件逐个计时。"""

import argparse
import time
from pathlib import Path
from time import perf_counter

from rapid_doc import RapidDoc, LayoutModelType, FormulaModelType

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", action="store_true", help="按顺序解析全部示例并计时")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    doc_path_list = [
        "demo/pdfs/示例1-论文模板.pdf",
        "demo/pdfs/示例7-研究报告.pdf",
        "demo/pdfs/比亚迪财报.pdf",
        "demo/images/table_10.png",
        "demo/images/seal_text_det.png",
        "demo/docx/test.docx",
        "demo/pptx/powerpoint_sample.pptx",
        "demo/xlsx/xlsx_07_gap_tolerance_.xlsx",
    ]

    engine = RapidDoc()
    for doc_path in doc_path_list:
        start_time = time.time()
        start = perf_counter()
        result = engine(
            root / doc_path,
            output_dir=root / "output",
            f_draw_layout_bbox=True,
            f_draw_span_bbox=True,
            f_dump_orig_pdf=True,
        )
        print(f"运行时间: {time.time() - start_time}秒")
        if args.batch:
            print(f"{doc_path}  {perf_counter() - start:.2f} 秒")
