"""修改 FILES，使用项目 .venv 直接运行；自动选择 PDF/Office 原生解析器。"""
import time
from pathlib import Path

from rapid_doc_rust import RapidDoc

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    # 本地相对路径在这里加 ROOT，URL 直接写字符串。
    ROOT / "demo/ms_office_docs/docx_01.docx",
    ROOT / "demo/ms_office_docs/xlsx_01.xlsx",
    ROOT / "demo/ms_office_docs/pptx_01.pptx",
    ROOT / "demo/pdfs/示例1-论文模板.pdf",
    ROOT / "demo/pdfs/49－长表格-密集型.pdf",
    ROOT / "demo/pdfs/比亚迪财报.pdf",
    ROOT / "demo/images/table_10.png",
    ROOT / "demo/images/seal_text_det.png",
]

if __name__ == "__main__":
    output = ROOT / "demo/output/rust-documents"
    # 与 Python 主包相同，按文件并发，结果顺序与 FILES 一致。
    engine = RapidDoc(output_dir=output, max_workers=2, pipeline_parallel="auto")
    start_time = time.perf_counter()
    results = engine(FILES, f_draw_layout_bbox=True, f_draw_span_bbox=True)
    for source, result in zip(FILES, results):
        print(f"{source.name if isinstance(source, Path) else source}: {len(result.middle_json['pdf_info'])} logical pages, {len(result.images)} assets")
    print(f"Total: {time.perf_counter() - start_time:.2f}s")
    print(f"Output: {output}")
