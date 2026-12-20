# 单图与批量模型识别

直接调用单个模型可以跳过 PDF 解析、页面调度和 Markdown 组装。模型实例可重复使用。输入一张图片返回一个 `ModelResult`，传入列表或元组时按输入顺序返回结果列表。空列表返回空列表。

## 运行示例

安装 RapidDoc 及推理依赖后，从仓库根目录运行以下命令。首次运行会下载本地缺少的模型。

```bash
python demo/demo_models.py
```

[demo_models.py](../demo/demo_models.py) 中的六个函数可以独立运行。只想试表格时，在文件底部保留 `demo_table()`，注释掉另外五个函数调用即可。结果保存在 `demo/output/models/`，再次运行会覆盖同名结果。

| 函数 | 自带样图 | 输出文件 |
| --- | --- | --- |
| `demo_ocr()` | [双栏页面](../demo/images/columns.png) | `ocr.png`、`ocr.json`、`ocr.txt` |
| `demo_layout()` | [双栏页面](../demo/images/columns.png) | `layout.png` |
| `demo_table()` | [表格](../demo/images/table.png) | `table.png`、`table.html` |
| `demo_formula()` | [公式](../demo/images/formula.png) | `formula.png`、`formula.tex` |
| `demo_seal()` | [印章](../demo/images/seal_text_det.png) | `seal.png` |
| `demo_orientation()` | [旋转页面](../demo/images/table_10_90.png) | `orientation.png` |

## Python

```python
from rapid_doc import RapidOCR

ocr = RapidOCR()
result = ocr("demo/images/columns.png")
print(result.text)
result.vis("output/ocr.png")
result.to_json("output/ocr.json")
result.to_text("output/ocr.txt")

# 按需拼接同一行的相邻碎片。
for page in ocr(["demo/images/columns.png", "demo/images/table.png"], merge_fragments=True):
    print(page.text)
```

支持本地路径、图片字节、PIL 图片、OpenCV BGR 数组。建议使用 8 位三通道图片。可视化按需执行，`vis()` 返回 BGR 数组。导出方法省略路径时只返回内容，传入路径会自动创建父目录。JSON 只包含预测结果和任务名，不含图片像素。

| 入口 | 建议输入 | 主要结果 | 可视化 |
| --- | --- | --- | --- |
| `RapidLayout` | 整页图片 | `boxes`、`polygon_points`、`class_names`、`scores`、`orders` | 分类、位置、置信度和顺序 |
| `RapidOCR` | 文字图片 | `boxes`、`txts`、`scores`、`orders`、`text` | 编号、文字框和右侧文字对照 |
| `RapidTable` | 单个表格 | `html`、`cell_bboxes`、`logic_points` | 默认使用 LynxTSR，只画单元格框 |
| `RapidFormula` | 单个公式 | `latex` | 原图和公式预览 |
| `RapidSeal` | 已定位的单个印章 | `boxes`、`txts`、`scores`、`text` | 文字轮廓、识别结果和矫正后的文字条 |
| `RapidOrientation` | 页面或有方向的裁图 | `angle`、`score`、`margin` | 原图与按预测角度逆时针矫正后的图片 |

```python
from rapid_doc import RapidLayout, RapidTable, RapidFormula, RapidSeal, RapidOrientation

layout = RapidLayout()
page = layout("demo/images/columns.png")
page.vis("output/layout.png")
regions = page.crop()

table = RapidTable()("demo/images/table.png")
table.to_html("output/table.html")
table.vis("output/table.png")

formula = RapidFormula()("demo/images/formula.png")
formula.to_text("output/formula.tex")
formula.vis("output/formula.png")

seal = RapidSeal()("demo/images/seal_text_det.png")
seal.vis("output/seal.png")
strips = seal.crop()

orientation = RapidOrientation()("demo/images/table_10_90.png")
orientation.vis("output/orientation.png")
```

如果只有整页图片，可先用版面模型定位，再将 `page.crop()` 中对应类别的区域交给表格、公式或印章模型。具体可检测类别取决于版面模型。印章模型识别印章内文字，不验证真伪。

公式预览可选安装 `pip install "rapid-doc[visualization]"`。渲染使用 Matplotlib MathText，缺少组件或遇到不支持的 LaTeX 指令时显示源文本。导出的 LaTeX 始终保留识别原文。

### OCR 阅读顺序

- 模型级 OCR 默认开启 `reading_order=True`，Python 和 Rust 都使用 XYCut++。传入 `reading_order=False` 可恢复引擎顺序。`orders[i]` 表示第 i 条结果在排序前的索引。排序无有效全排列时保留原顺序。
- 默认 `merge_fragments=False`，避免相邻表格字段或票据金额被拼接。
- `merge_fragments=True` 只拼接相邻片段的纯文本。最小行高为 h 时，要求纵向重叠至少 0.8h、横向间距介于 0 与 h。两个 ASCII 字母或数字之间加空格。原始框、逐框文字和分数保持对应。
- 两个参数均可在创建 OCR 实例时设置，也可单次覆盖。对混有标题、表格、图注的整页文档，`RapidDoc` 还会结合版面语义处理。

### 配置

模型目录沿用 `RAPID_MODELS_DIR`。Python 版面、表格、公式可传 `model_type`、`model_dir_or_path` 和 `engine_cfg`，方向模型可传 `model_path`，印章可传 `ocr_config`。OCR 支持原有的 `config_path` 和 `params`。

```python
from rapid_doc import RapidOCR

ocr = RapidOCR(params={
    "Det.model_path": "/models/det.onnx",
    "Rec.model_path": "/models/rec.onnx",
})
```

## Rust 和原生 Python 绑定

Rust 的 `rapiddoc::models` 复用模型配置、缓存和设备选择。只解析当前任务需要的模型。原生接口接受 PNG 字节。使用 `Task::Layout`、`Ocr`、`Table`、`Formula`、`Seal`、`Orientation` 切换任务。

```rust
use rapiddoc::models::{ImageModel, Options, Task};
use rapiddoc::{RapidDocConfig, RuntimeResources};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut model = ImageModel::new(Task::Ocr, RapidDocConfig::default(), RuntimeResources::default())?;
    let png = std::fs::read("demo/images/columns.png")?;
    let result = model.predict_png(&png, Options::default())?;
    std::fs::write("ocr.json", result.to_json()?)?;
    std::fs::write("ocr.txt", result.to_text())?;
    std::fs::write("ocr.svg", result.vis(&png)?)?;
    let batch = model.predict_batch(&[png], Options::default())?;
    assert_eq!(batch.len(), 1);
    Ok(())
}
```

原生 Python 绑定保持相同的六个类名。安装包含新原生扩展的版本后可独立使用，无需安装 Python 版 RapidDoc。传入非 PNG 图片、PIL 图片或数组需要 Pillow。

```python
from rapid_doc_rust import RapidOCR

model = RapidOCR(device="cuda", reading_order=True)
result = model("demo/images/columns.png")
result.vis("ocr.svg")
result.to_json("ocr.json")
print(result.to_text())
```

Rust 可视化生成内嵌原图的 SVG。公式显示 LaTeX 源文本，印章显示轮廓和识别文字。独立版面支持 PP-DocLayoutV3/V4，独立表格使用 SLANet Plus 和 OCR。Rust 的表格 HTML 与 Python 的外层标签、空白格式可能不同。模型配置及运行库路径见 [Rust 模型配置](rust-models.md)。

## 可视化与导出

- OCR 左侧显示框和序号，右侧按原坐标排版文字。`vis(show_order=False)` 隐藏序号，`show_score=True` 显示分数，`mode="list"` 切换为列表。
- 表格默认使用 `mode="cells"`。`mode="logic"` 额外显示从 0 开始的行列范围。`to_html()` 和 `to_text("table.html")` 导出带 UTF-8 声明和边框样式的网页，`result.html` 保留原始内容。
- Rust 使用 `vis_with` 传入 `PreviewOptions`。文档解析选项为 `ParseOptions.dump_orig_pdf` 和 `draw_line_sort`。
- Python 和原生绑定均可调用 `RapidDoc()(["a.pdf"], output_dir="output", f_dump_orig_pdf=True, f_draw_line_sort_bbox=True)`。两项默认关闭，分别输出完整原始 PDF 和解析页的阅读顺序标注 PDF。
