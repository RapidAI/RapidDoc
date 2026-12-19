"""运行六个独立模型示例。只试一个模型时，保留底部对应的函数调用即可。"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMAGES = HERE / "images"
OUTPUT = HERE / "output" / "models"

# 运行脚本或单独导入示例时，优先使用当前仓库的 SDK。
sys.path.insert(0, str(HERE.parent))

from rapid_doc import RapidFormula, RapidLayout, RapidOCR, RapidOrientation, RapidSeal, RapidTable  # noqa: E402


def demo_ocr():
    """文字识别，默认按阅读顺序输出。"""
    ocr = RapidOCR()
    result = ocr(IMAGES / "columns.png")
    print(result.text)
    result.vis(OUTPUT / "ocr.png")
    result.to_json(OUTPUT / "ocr.json")
    result.to_text(OUTPUT / "ocr.txt")

    # 批量识别时也可以合并同一行的相邻文字片段。
    # for page in ocr([IMAGES / "columns.png"], merge_fragments=True):
    #     print(page.text)


def demo_layout():
    """版面分析，按检测区域裁图。"""
    page = RapidLayout()(IMAGES / "columns.png")
    page.vis(OUTPUT / "layout.png")
    regions = page.crop()
    print(f"版面区域数 {len(regions)}")


def demo_table():
    """表格识别，导出带边框的 HTML。"""
    table = RapidTable()(IMAGES / "table.png")
    table.to_html(OUTPUT / "table.html")
    table.vis(OUTPUT / "table.png")


def demo_formula():
    """公式识别，导出 LaTeX。"""
    formula = RapidFormula()(IMAGES / "formula.png")
    formula.to_text(OUTPUT / "formula.tex")
    formula.vis(OUTPUT / "formula.png")


def demo_seal():
    """印章识别，裁出矫正后的文字条。"""
    seal = RapidSeal()(IMAGES / "seal_text_det.png")
    seal.vis(OUTPUT / "seal.png")
    strips = seal.crop()
    print(f"印章文字条数 {len(strips)}")


def demo_orientation():
    """方向识别，对照原图和矫正后的图片。"""
    orientation = RapidOrientation()(IMAGES / "table_10_90.png")
    orientation.vis(OUTPUT / "orientation.png")
    print(f"旋转角度 {orientation.angle}°")


if __name__ == "__main__":
    demo_ocr()
    demo_layout()
    demo_table()
    demo_formula()
    demo_seal()
    demo_orientation()
    print(f"输出目录 {OUTPUT}")
