"""批量解析示例。可在命令行传入多个文件路径，替换默认样本。

使用 RapidDoc 的标准输出，不额外复制原件或写出模型原始结果和 content_list_v2。
"""
import sys
from pathlib import Path

from rapid_doc import RapidDoc


HERE = Path(__file__).resolve().parent
SAMPLES = [
    HERE / "pdfs/49－长表格-密集型.pdf",
    HERE / "images/table_10.png",
    HERE / "docx/test.docx",
    HERE / "pptx/powerpoint_sample.pptx",
    HERE / "xlsx/xlsx_07_gap_tolerance_.xlsx",
]


def main(files: list[Path]) -> None:
    if len({path.stem.casefold() for path in files}) != len(files):
        raise ValueError("请使用不同的文件主名，避免同名文档覆盖输出。")
    output_dir = HERE / "output"
    engine = RapidDoc(
        parse_method="auto",
        max_workers=2,  # 最多同时解析两份文件，结果按 files 的顺序返回。
        pipeline_parallel="auto",
        # 可选配置，完整参数见 docs/analyze_param.md。
        # formula_config={"model_type": "pp_formulanet_plus_m"},
        # table_config={"use_rule_table": False},
    )
    results = engine(
        files,
        output_dir=output_dir,
        f_draw_layout_bbox=True,  # 为 PDF 和图片绘制版面框
        f_draw_span_bbox=True,  # 绘制文本行和公式框
    )
    for source, result in zip(files, results):
        print(f"{source.name}：{len(result.markdown)} 个 Markdown 字符，{len(result.images)} 张图片")
    print(f"输出目录：{output_dir}")

    # 可选：将已生成的 Markdown 转为 HTML 或 Word（Word 需要 Pandoc）。
    # from rapid_doc.utils.markdown_to_html import markdown_file_to_html
    # from rapid_doc.utils.markdown_to_word import markdown_file_to_docx
    # md = output_dir / "test/office/test.md"
    # markdown_file_to_html(str(md))
    # markdown_file_to_docx(str(md))


if __name__ == "__main__":
    main([Path(arg) for arg in sys.argv[1:]] or SAMPLES)
