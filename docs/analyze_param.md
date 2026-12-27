# 参数使用

## 文档并发与流水线

低内存机器建议保留默认的 `pdf_pages_batch`。手动缩小它会改变跨页表格合并和段落处理的范围。Python 在可用内存不足 8 GiB 时对多页 PDF 采用进程内渲染。在可用内存不足 3 GiB 且推理窗口超过 4 页时，使用系统临时目录映射页面像素。请为临时目录预留空间，Linux 可通过 `TMPDIR` 指向本地磁盘。多个长文档同时处理时可以用 `max_workers=1` 降低峰值。

```python
from rapid_doc import RapidDoc  # 也可使用 rapid_doc_rust

engine = RapidDoc(max_workers="auto", pipeline_parallel="auto")
files = ["demo/pdfs/03.pdf", "demo/pdfs/05.pdf"]
results = engine(files, output_dir="output")
for path, result in zip(files, results):
    print(path, result.markdown[:100])
```

Python 和 Rust 绑定都用 `engine(files)`。单个输入返回一个结果，列表输入按原顺序返回结果列表。Rust 原生接口为 `parse_batch`。运行 `python demo/demo.py demo/pdfs/03.pdf demo/pdfs/05.pdf` 可使用仓库中的样本。

- `max_workers="auto"` 默认在每次多文档调用开始时按可用逻辑核心、剩余内存和 CUDA 空闲显存选择 1、2 或 4 个工作线程。Rust 原生使用默认配置的 `rapiddoc::sdk::AUTO_WORKERS`。传入正整数可固定文档并发数，1 表示逐文件处理。
- CPU 至少 4 个可用逻辑核心时最多 2 并发，至少 20 个时最多 4 并发。CUDA 至少 4 个核心和 6 GiB 空闲显存时最多 2 并发，至少 8 个核心和 12 GiB 空闲显存时最多 4 并发。取 `nvidia-smi` 报告的多卡最小空闲显存，查询失败时保守串行。
- CPU 可用内存不足 6 GiB、CUDA 主机可用内存不足 8 GiB 或探测失败时串行。达到上述内存要求时最多 2 并发，至少 16 GiB 才可启用 4 并发。自动模式每次最多提交工作线程数的 2 倍文件，达到 16 GiB 后最多提交 4 倍。提交窗口不限制已返回结果的累计内存，处理长文档或共享服务器时可手动降低并发。
- Python 主包使用 RapidFormula-M 的 CPU 内置解码器时，可用逻辑核心至少 16 且至少为算子线程数的 4 倍、可用内存至少 8 GiB 时，默认每组最多 8 张裁图，两个任务独立推理。显式传入 `formula_config={"batch_num": 1}` 可逐张处理。Rust 的 RapidFormula-M 在 CPU 上自动选取可用逻辑核心数的四分之一作为算子线程数，最少 1，最多 4，显式正整数线程设置优先。
- 每份 PDF 独立分页、合并和导出。增加线程数不会拆分单个长 PDF。Python 不再把不同文件的页面放入同一推理批次，即使单线程也逐文件处理。与旧版跨文件合批相比，识别结果可能有细微差异。
- Python 串行准备 PDF 页面，渲染仍可使用已有子进程池。可能改变行内公式框的重试先于 OCR 完成。Rust 在单个窗口包含多个公式分组时，可在识别下一组公式时检测上一组文字。
- 文件流、自定义写入器或可能冲突的导出名会触发串行处理。Python 主包使用自定义模型时也会串行。导出时请使用不同文件主名，串行仍可能覆盖同名文件。

`pipeline_parallel="auto"` 在设备配置为 CUDA 且批次允许时自动重叠公式识别和 OCR 检测。要确保启用 CUDA 调度，可设置 `RAPID_DOC_DEVICE_MODE=cuda`。设备配置本身为 `auto` 时，调度保持串行。传入 `True` 可以在其他设备上试用，`False` 关闭。保留原有公式和 OCR 批次、页码及跨页合并。DirectML 下 RapidFormula-M 与 RapidFormula-PDF 整体使用 CPU，其他模型沿用各自的设备配置。

## 关闭表格或公式识别（Python 主包及 Rust 绑定）

```python
from rapid_doc import RapidDoc

engine = RapidDoc(
    table_enable=False,
    formula_enable=False,
    table_config={"disabled_mode": "text"},
    formula_config={"disabled_mode": "both"},
)
```

`table_config` 和 `formula_config` 的 `disabled_mode` 独立生效，用于关闭对应模型后检测到的表格和行间公式（行内公式随正文处理）。在 `formula_config={"model_type": "rapid_formula_pdf"}`（纯电子版轻量模式，不加载视觉公式模型）下，扫描页或 `RapidFormula-PDF` 未命中的正文行间公式同样按 `formula_config["disabled_mode"]` 自动回退（表格内未命中的公式直接由表格自身的原生文本/OCR 处理）。

| 模式 | 默认 Markdown 和图片输出 |
| --- | --- |
| `text`（默认） | 优先提取 PDF 原生文字，区域无可用文字时尝试 OCR，仍为空才输出截图 |
| `image` | 只输出截图，沿用原行为 |
| `both` | 同时输出文字和截图，无文字时只输出截图 |

扫描件和强制 OCR 模式直接使用 OCR。表格按行输出，公式为普通文字，复杂公式和表格列关系可能失真。需要核对原貌时建议使用 `both`。
文字回退成功时，`content_list_json` 中的 `type` 为 `text`，`original_type` 为 `table` 或 `equation`。保留截图时可通过 `img_path` 获取图片路径。
启用表格模型时的质量回退仍由 [fallback_to_text](table-fallback.md) 控制。

## 底层解析参数

```python
from rapid_doc.backend.pipeline.pipeline_analyze import doc_analyze as pipeline_doc_analyze


def doc_analyze(
        pdf_bytes_list,
        lang_list,
        parse_method: str = 'auto',
        formula_enable=True,
        table_enable=True,
        layout_config=None,
        ocr_config=None,
        formula_config=None,
        table_config=None,
        checkbox_config=None,
)
```
在mineru参数基础上新增了layout_config、ocr_config、formula_config、table_config、checkbox_config参数

### 小页面 PDF 放大

RapidDoc 的 Python 和 Rust 默认保持原渲染比例。设置环境变量 `RAPIDDOC_PDF_AUTO_UPSCALE=1` 开启，设为 `0` 关闭。MinerU 4.4.4 的共享 PDF 渲染入口默认继承 DocVortex 设置，两者未配置时开启。RapidDoc 保留原默认值以便对照评测，不读取 MinerU 的环境变量。

开启后，小页面按长短边等比放大至 A4 范围内，增幅不超过 1% 时跳过。自动放大上限为 320 DPI，仍受原有像素边长限制。显式指定更高 DPI 时不会因自动上限而降采样。扫描页根据图像像素数和实际放置尺寸限制放大，忽略不可见文字和单个简单边框。检查最多 256 个对象和 15 层 Form。空页或超出检查预算时沿用基础 DPI。放大可能增加耗时和内存占用。

### 长页 PDF 预处理

```python
from pathlib import Path
from rapid_doc import prepare_long_page_pdf

result = prepare_long_page_pdf(Path("webpage.pdf").read_bytes())
pdf_bytes = result.pdf_bytes
```

将 `pdf_bytes` 交给原有 Python 解析入口。`page_mappings` 记录输出页、源页和从源页顶部向下的点坐标区间，页索引从零开始。`prepared` 为 `False` 时，返回原件字节和 `reason`。

当前支持可验证的矢量切分，以及兼容的整页单图 PDF 提取。单图切片使用无损编码，页宽和源页点坐标保持一致。拆分页保留普通外部链接，其他 URI 方案计入 `omitted_links`。带表单、目录书签或内部跳转等未支持结构的文档沿用原件。

矢量切分支持配对正确的段落及页眉页脚标记，可保留内联语言和内容编号。依赖结构树、图层、替代文本或命名属性的标记仍按所选策略回退。

`native_strategy="auto"` 优先使用上述方式，矢量切分失败时尝试条带渲染。`native_strategy="raster"` 可直接对符合条件的长页使用条带渲染。默认 `"vector"`。条带渲染默认 144 DPI，宽度最多 1440 像素，可用 `raster_dpi` 指定 DPI。切分位置必须有贯穿全宽的近白空带，找不到安全切点时返回原件。

栅格分页通过 OCR 解析文字，映射中的 `strategy` 为 `"render_page"`。自动回退会在 `fallback_reason` 中记录矢量失败的原因。

将分页结果直接传入 Python 的 `RapidDoc` 可在 `auto` 模式下逐页选择解析方式。渲染页和整页单图切片走 OCR，其他页分别根据文字和图像证据判断。也可以在同一批次中传入分页结果和普通文件。页范围使用分页后的页索引。

```python
from rapid_doc import RapidDoc

parsed = RapidDoc()(result, parse_method="auto")
```

在 Python 和 Rust 的电子 PDF 文本提取路径中，若 PDFium 明确标记了非空白字符的 Unicode 映射错误，程序会把受影响的普通横向文字框送入后置 OCR。裁图不可用、对比度不足、识别内容为空或置信度低于 0.8 时保留原文。此规则不覆盖独立的表格识别、竖排文字或直接采用 DocVortex 原生文本的块。

传入 PDF 字节仍使用原有的文档级判断。显式指定 `txt` 或 `ocr` 时使用指定模式。

Rust SDK 用 `paginate_long_page_pdf` 准备长页 PDF。默认使用 `LongPageStrategy::Vector`，保留文字层并校验字符坐标。`Auto` 优先无损切分符合条件的整页单图 PDF，并对其他长页尝试矢量分页，失败时重试栅格分页。`Raster` 直接生成图像切片。普通页沿用原页内容。

```rust
use rapiddoc::pagination::{paginate_long_page_pdf, LongPagePaginationOptions, LongPageStrategy};
use rapiddoc::ParseOptions;
use rapiddoc_core::Limits;

let options = LongPagePaginationOptions {
    strategy: LongPageStrategy::Auto,
    ..Default::default()
};
let result = paginate_long_page_pdf(pdfium_library, pdf_bytes, &options, &Limits::default())?;
let parsed = engine.parse_prepared_pdf(&result, &ParseOptions::default(), &mut |_| Ok(()))?;
```

`page_mappings` 记录实际分页策略和源坐标。未能分页时，`pdf_bytes` 为原件，`reason` 说明原因。解析阶段的 `auto` 逐页选择原生文字或 OCR，结果记录在 `metadata["page_text_routes"]`。

单图无损提取支持铺满页面、等比例放置的 8 位 RGB 或灰度图像，接受无压缩、Flate 和符合条件的 JPEG。切片沿贯穿全宽的近白空带切分，`strategy` 为 `extract_image`，解析时走 OCR。多张图、裁剪或文字叠层由其他分页路径处理。

Rust 入口按同样的空带规则分页，保留普通页和可映射的外部链接。带未支持结构或无安全切点时，`reason` 说明原因，`pdf_bytes` 指向原件。

### 长图预处理

```python
from pathlib import Path
from rapid_doc import prepare_image_pdf

result = prepare_image_pdf(Path("screenshot.png").read_bytes(), dpi=200)
pdf_bytes = result.pdf_bytes
```

Python 的 `prepare_image_pdf` 对至少 400 万像素、满足长图比例的常规 8 位非交错 RGB、RGBA 和灰度 PNG 自动分带解码。透明部分按白底合成。解码过程中会临时写入每像素 3 字节的 RGB 数据，返回前关闭临时文件。带 ICC、EXIF、调色板或特殊附加块的输入沿用整图解码。两条路径都受原有 6400 万像素上限约束。

长图仅在贯穿全宽的近白色空带切分。`source_y_ranges_px` 记录转正后图片的像素行区间，切片保留归一化后的 RGB 像素。找不到安全切点时保留整图为一页，`reason` 为 `no_safe_cut`。

#### 0、环境变量

推理和模型下载优先读取 `RAPID_DOC_DEVICE_MODE`。未设置、空字符串或仅含空白时，兼容读取 `MINERU_DEVICE_MODE`。两者都没有值时，Python 版（`rapid-doc`）默认使用 `auto`，仍保留显式启用的 ONNX 引擎设备配置。昇腾用户请显式设置 `npu:0`。Rust 绑定（`rapid-doc-rust`）仍默认使用 CPU。

RapidDoc 创建的 CPU 推理会话默认关闭线程忙等，减少等待任务时的 CPU 占用。Python 版可在模型的 `engine_cfg` 中设置 `cpu_spinning=True` 重新开启。外部传入的会话和 RapidOCR 已有的会话沿用原配置。Rust Python 绑定可传入 `RapidDoc(cpu_spinning=True)`。在 `auto` 模式下，该选项只作用于 CPU 会话，不改变 GPU 选择。升级后旧的自动校准缓存会失效，首次使用会重新校准。

```bash
# auto 按运行库选择 GPU，初始化失败回退 CPU。也可指定 cpu、cuda:0、dml:0、webgpu、npu:0。
os.environ['RAPID_DOC_DEVICE_MODE'] = "cpu"

# auto 选中 DirectML 或 WebGPU 时，首次输入各预热一次，再各计时一次。
# 任一耗时低于 5 ms，或 GPU 耗时在 CPU 的 65% 到 125% 之间时，再各测两次取中位数。
# 输出不一致、GPU 探测失败或节省时间不超过 10% 时使用 CPU。
# PP-DocLayoutV4 比较解码后的框、类别、阅读顺序、方向、置信度和多边形。遇到空白页时推迟校准。
# PP-FormulaNet 在 DirectML 和 WebGPU 下只校准编码器，循环解码由 CPU 执行。
# 校准只反映首次输入和当时的负载。输入尺寸变化大时，可显式指定设备。
# DirectML 自动校准时，超过识别模型标准宽度的 OCR 输入直接用 CPU，避免逐宽度编译。
# 为避免 DirectML 释放一个会话导致其他会话崩溃，首次校准淘汰的 DirectML 会话会随模型保留。
# 后续进程命中 CPU 决策时不会创建对应 GPU 会话。
# os.environ['RAPID_DOC_CALIBRATION'] = "0"  # 禁用校准和缓存读取
# 缓存只写入决策、计时或不一致原因，不保存输入和输出。换目录后可重新校准。
# os.environ['RAPID_DOC_CALIBRATION_DIR'] = r'D:\rapid_doc\calibration'

# 模型文件存储目录。如果不设置会默认下载到rapid_doc项目里面
os.environ['RAPID_MODELS_DIR'] = r'D:\CodeProjects\doc\RapidAI\models'

# 是否启用图片方向矫正，开启后，可以自动识别并矫正 90°、270°的图片
os.environ['USE_DOC_ORIENTATION_CLASSIFY'] = "true" 
```
#### 1、使用gpu推理
```bash
# 新环境直接选择 GPU extra，不会自动安装 CPU 版 Runtime
pip install "rapid-doc[gpu]"
# CUDA/cuDNN 对应要求：
# https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements
```
```python
# 在 Python 中指定 GPU（必须在导入 rapid_doc 之前设置）
import os
# 使用默认 GPU（cuda:0）
os.environ['RAPID_DOC_DEVICE_MODE'] = "cuda"
# 或指定 GPU 编号，例如使用第二块 GPU（cuda:1）
os.environ['RAPID_DOC_DEVICE_MODE'] = "cuda:1"

# paddleocr-vl模型配置
os.environ['PADDLEOCRVL_VERSION'] = "v1.8"  # 支持 v1、v1.5、v1.6、v1.8，须与服务版本一致
os.environ['PADDLEOCRVL_VL_REC_BACKEND'] = "vllm-server"
os.environ['PADDLEOCRVL_VL_VL_REC_SERVER_URL'] = "http://localhost:8118/v1"
```

#### 2、layout_config 版面解析参数说明如下：

|  参数名   |   说明    |         默认值         | 备注 |
| :-------: |:-------:|:-------------------:|:--:|
| model_type |   模型    | PP_DOCLAYOUTv3 |  |
| docvortex_mode | 内置 PDF 规则解析 | off | rule：原生优先，失败回退 model_type；rule_plus_s：额外补公式/印章；无需安装外部 DocVortex |
| docvortex_min_text_coverage | Python / Rust 原生纯文字页覆盖率下限 | 0 | 默认关闭。可试用 0.9。仅在配置 PP 回退时生效，按字符中心采样，PP 需至少多覆盖 5 个百分点且无明显碎片化才替换原生结果。含表格、图片或公式的原生版面不参与。 |
| docvortex_layout_diagnostics | 记录原生版面的公式裁片冲突 | False | `rule` 模式可开启。Python 的 `rule_plus_s` 也支持。诊断仅用于日志和 Rust 的布局路由元数据 |
| layout_shape_mode |  版面框形状  | PP_DOCLAYOUTv3 | "rect" / "auto" |
| conf_thresh  |   阈值    |     0.5（_S为0.2）     |  |
| batch_num |  批处理大小  |          1          |  |
| model_dir_or_path |  模型路径   |        None         |  |
| markdown_ignore_labels | 忽略的版面类型 |        ["number","footnote","header","header_image","footer","footer_image","aside_text",]        |  |
示例：

```python
from rapid_doc import LayoutModelType  # 兼容旧写法: from rapid_doc.model.layout.rapid_layout_self import ModelType as LayoutModelType

layout_config = {
    "model_type": LayoutModelType.PP_DOCLAYOUT_L,
    "conf_thresh": 0.4,
    "batch_num": 1,
    "model_dir_or_path": "C:\ocr\models\ppmodel\layout\PP-DocLayout-L\pp_doclayout_l.onnx"
}
```

#### 3、ocr_config OCR识别参数说明如下：
Python 版已内置基于 RapidOCR 3.10.0 的推理代码，无需安装 `rapidocr`。正文 OCR 优先使用显式指定的 `Det.model_path` 和 `Rec.model_path`。默认的 PP-OCRv6 检测和识别模型、印章检测模型及方向模型按需下载并校验 SHA256。缓存目录优先使用 `RAPID_MODELS_DIR`，其次为 `RAPIDDOC_MODEL_DIR`，默认使用 `~/.cache/rapid_doc/models`。正文 OCR 也可单独设置 `Global.model_root_dir`。印章识别独立使用默认权重。

正文和独立 RapidTable 的 OCR 只执行检测与识别。已移除文本行方向分类，旧配置请删除 `Global.use_cls` 和 `Cls.*`。页面方向检测与表格类型分类仍可独立使用。表格的 `use_word_box` 按需启用文字坐标计算。正文默认使用 PP-OCRv6 small。其他版本或语言需通过 `Det.model_path` 或 `Rec.model_path` 指定本地 ONNX 文件，不按语言下载模型。自定义阿拉伯语识别模型可设置 `Rec.lang_type="arabic"` 并安装 `rapid-doc[rtl]`。

|        参数名        |            说明            |                      默认值                      |                                             备注                                              |
|:-----------------:|:------------------------:|:---------------------------------------------:|:-------------------------------------------------------------------------------------------:|
|   custom_model    |          自定义模型           |                                               |                                                                                             |
|    engine_type    |       det和rec的推理引擎       |           ONNXRUNTIME            |      
|   use_det_mode    | 文本检测框模式：auto（默认）、txt、ocr |                     auto                      | 1、txt只会从pypdfium2获取文本框，保留pdf中的图片<br/>2、ocr只会从OCR-det获取文本框<br/>3、auto先从pypdfium2获取文本框，提取不到再使用OCR-det提取 |
| Rec.rec_batch_num |         识别批处理大小         |                       6                       |                                                                                             |

更多选项见[内置 OCR 配置](../rapid_doc/model/ocr/runtime/config.yaml)。自定义识别模型如果没有内嵌字符表，请通过 `Rec.rec_keys_path` 指定对应的字典文件。

示例：
```python
ocr_config = {
    "Det.model_path": "/models/custom_det.onnx",
    "Rec.model_path": "/models/custom_rec.onnx",
    # "Rec.rec_keys_path": "/models/keys.txt",
    "Rec.rec_batch_num": 6,
}
```

#### 4、formula_config 公式识别参数说明如下：

默认混合模式（`pdf_fastpath=True`）对电子版 PDF 的行内和行间公式都优先使用 `RapidFormula-PDF`。扫描页、双层隐藏 OCR 页、旋转页、含前景图片或隐藏文字的公式框、需要遮盖编号的公式等交给视觉模型（默认 `RapidFormula-M`）。图片仅擦边或满足底图判定时，不会仅因重叠触发回退。

字形冲突、重音或上下标缺失、定界符错配、矩阵行宽不一致和置信度不足等风险会触发视觉回退。对于跨行截断的公式片段，若括号序列与 PDF 原文一致且未发现其他风险，则保留片段，不自动补全缺失内容。

纯 PDF 模式（`model_type="rapid_formula_pdf"`）不加载视觉模型。遇到疑似连字、函数名歧义等情况会尽量保留 LaTeX，结果可能包含误识别。页面不符合条件、符号丢失或严重结构错误等情况仍可能没有输出。

Python 在遇到符合条件的公式时才加载默认 PDF 公式模型。自动加载失败会记录告警并使用视觉模型。显式指定 PDF 模型路径或选择纯 PDF 模式时，初始化失败会报错。DirectML 与 WebGPU 下 `RapidFormula-PDF` 固定使用 CPU，CUDA / NPU / OpenVINO / CoreML 沿用设备配置。传入 `custom_model` 时自动停用 `pdf_fastpath`。

|        参数名        |   说明    |         默认值          |                备注                 |
|:-----------------:|:-------:|:--------------------:|:---------------------------------:|
|   custom_model    |  自定义模型  | None | 传入后自动关闭 `pdf_fastpath` |
|    model_type     |   模型    | RAPID_FORMULA_M | 可选 `RAPID_FORMULA_M`、`RAPID_FORMULA_PDF`（纯电子版轻量模式，不加载视觉模型）、`PP_FORMULANET_PLUS_S/M/L` |
|    engine_type    |  推理引擎   | ONNXRUNTIME |                                   |
|   pdf_fastpath    | 电子版 PDF 公式矢量快路径 | True | 混合模式对行内及行间公式优先使用 `RapidFormula-PDF`，设为 `False` 全部使用视觉模型 |
| pdf_model_dir_or_path | `RapidFormula-PDF` 模型路径 | None | 不设置自动下载 `rapid_formula_pdf.onnx` 并校验 SHA256 |
|   disabled_mode   | 关闭公式模型或纯 `RAPID_FORMULA_PDF` 未命中时的回退方式 | text | 可选 `text`（原生文本/OCR，空则截图）、`image`（仅截图）、`both`（图文均保留）；仅作用于正文行间公式（表格内公式由表格自身文本/OCR 处理） |
|   formula_level   | 公式识别等级  |          0           | 公式识别等级，默认为0，全识别。1:仅识别行间公式，行内公式不识别 |
|     batch_num     |  公式批处理大小  | RapidFormula-M 原生 CUDA 默认 8，其他默认 1 | 同时控制 [CUDA 解码并行数](rapidformula.md)，最多 32 路，优先于环境变量 `RAPIDDOC_FORMULA_CUDA_BATCH` |
| model_dir_or_path |  模型路径   |         None         |              不设置自动下载              |
示例：

```python
from rapid_doc import FormulaModelType  # 兼容旧写法: from rapid_doc.model.formula.rapid_formula_self import ModelType as FormulaModelType

# 1. 默认开启电子版快路径 + RapidFormula-M 视觉兜底，通常无需配置；按需覆盖：
formula_config = {
    "pdf_fastpath": True,  # 设为 False 关闭电子版快路径，全部走视觉模型
    # "pdf_model_dir_or_path": r"C:\models\rapid_formula_pdf.onnx",
    "formula_level": 0,    # 0: 全识别（默认）；1: 仅识别行间公式
    "batch_num": 1,
}

# 2. 纯电子版轻量模式（仅加载 RapidFormula-PDF，不加载视觉模型；扫描页/未命中公式按 disabled_mode 回退）：
# formula_config = {
#     "model_type": FormulaModelType.RAPID_FORMULA_PDF,
#     # "disabled_mode": "text",  # 可选 "text"（默认） / "image" / "both"
# }

# 3. 纯视觉模式 / 切换视觉模型（显式关闭电子版快路径，便于与默认模式对比效果）：
# formula_config = {
#     "model_type": FormulaModelType.PP_FORMULANET_PLUS_M,
#     "pdf_fastpath": False,
# }
```

#### 5、table_config 表格识别参数说明如下：

|                     参数名                      |            说明             |              默认值               |                              备注                               |
|:--------------------------------------------:|:-------------------------:|:------------------------------:|:-------------------------------------------------------------:|
|                 custom_model                 |           自定义模型           |                                |                                                               |
|                disabled_mode                 |        关闭表格识别时的回退方式        |             text               | 可选 `text`（原生文本/OCR，空则截图）、`image`（仅截图）、`both`（图文均保留）；仅在 `table_enable=False` 时生效 |
|                  force_ocr                   |       表格文字是否强制使用ocr       |             False              |            根据 parse_method 来判断是否需要ocr还是从pdf中直接提取文本            |
|              skip_text_in_image              |       是否跳过表格里图片中的文字       |              True              |                  如表格单元格中嵌入的图片、图标、扫描底图等，里面的文字                  |
|              rule_table_engine              | 内置规则表格引擎 | docvortex | docvortex：迁入的原生表格；pdfium：原有 PDFium 规则实现 |
|                use_rule_table                |     优先基于 PDFium 规则解析      |             True              |          非 OCR PDF 的高置信度有线表格优先使用 PDFium 原生字符与矢量线解析            |
|           rule_table_score_threshold         | 规则 HTML 低于该分数时回退当前配置的表格模型 |             0.90              | 原生规则表格低于阈值时回退当前配置的表格模型 |
| model_type | 表格结构模型 | lynxtsr | LynxTSR FP32，可显式选择 unet_slanet_plus 等模型 |
| lynxtsr_ocr_refine | 跨列文字拆分和空单元格补识别 | True | 使用 LynxTSR 时生效 |
|                 engine_type                  |           推理引擎            | ONNXRUNTIME |                             None                              |  ONNX Runtime / OpenVINO (LynxTSR, Table Transformer: ONNX Runtime) |
|                 use_word_box                 |        使用单字坐标匹配单元格        |              False              |                                                               |
|              use_compare_table               |   启用表格结果比较（同时跑有线/无线并比对）   |             False              |       如果开启，分类判断为有线表格时，也会用无线表格模型识别，然后比较两个模型选择有效单元格识别结果多的       |
|             table_formula_enable             |          表格内公式识别          |              True              | Python 和 Rust 会在公式识别前复用表格方向判断，将确认旋转的表内公式裁图转正；单元格匹配使用同步旋转后的公式坐标，原页坐标保持不变。 |
|              table_image_enable              |          表格内图片识别          |              True              |                                                               |
|            extract_original_image            |        是否提取表格内原始图片        |             False              |                                                               |
|              model_dir_or_path               |           模型地址            |              None              |                 单个模型使用。如SLANET_PLUS                  |
|                cls.model_type                |          表格分类模型           |             PADDLE_CLS              |                                                               |
|            cls.model_dir_or_path             |         表格分类模型地址          |              None              |                                                               |
|            unet.model_dir_or_path            |        UNET表格模型地址         |              None              |                                                               |
|        slanet_plus.model_dir_or_path         |     SLANET_PLUS表格模型地址     |              None              |                                                               |
|         wired_cell.model_dir_or_path         |         有线单元格模型地址         |              None              |                         配置SLANEXT时使用                          |
|       wireless_cell.model_dir_or_path        |         无线单元格模型地址         |              None              |                         配置SLANEXT时使用                          |
|        wired_table.model_dir_or_path         |         有线表结构模型地址         |              None              |                         配置SLANEXT时使用                          |
|       wireless_table.model_dir_or_path       |         无线表结构模型地址         |              None              |                         配置SLANEXT时使用                          |
示例：

```python
from rapid_doc import TableModelType, EngineType as TableEngineType  # 兼容旧写法: from rapid_doc.model.table.rapid_table_self import ModelType as TableModelType, EngineType as TableEngineType

table_config = {
    # "force_ocr": False, # 表格文字，是否强制使用ocr，默认 False 根据 parse_method 来判断是否需要ocr还是从pdf中直接提取文本
    # 注：文字版pdf可以使用pypdfium2提取到表格内图片，扫描版或图片需要使用PP_DOCLAYOUT_PLUS_L/PP_DOCLAYOUTv2/PP_DOCLAYOUTv3版面识别模型，才能识别到表格内的图片
    # "skip_text_in_image": True, # 是否跳过表格里图片中的文字（如表格单元格中嵌入的图片、图标、扫描底图等）

    # "model_type": TableModelType.SLANETPLUS,
    # "model_type": TableModelType.LYNXTSR,  # 默认
    # "model_type": TableModelType.UNET_SLANET_PLUS,  # 有线表格使用unet，无线表格使用slanet_plus
    # "model_dir_or_path": "", #单个模型使用。如SLANET_PLUS

    # "use_compare_table": False,  # 启用表格结果比较（同时跑有线/无线并比对），默认 False
    # "table_formula_enable": False, # 表格内公式识别
    # "table_image_enable": False, # 表格内图片识别
    # "extract_original_image": False # 是否提取表格内原始图片，默认 False
    # "cls.model_type": TableModelType.PADDLE_CLS, # 表格分类模型
    # "cls.model_dir_or_path": "", # 表格分类模型地址
    # "unet.model_dir_or_path": "", # UNET表格模型地址
    # "slanet_plus.model_dir_or_path": "", # SLANET_PLUS表格模型地址

    # "engine_type": TableEngineType.ONNXRUNTIME,  # 统一设置推理引擎
}
```

#### 6、checkbox_config 复选框识别参数说明如下：

|  参数名   |   说明   |  默认值  | 备注 |
| :-------: |:------:|:-----:|:--:|
| checkbox_enable |  是否识别复选框  | False | 基于opencv，有可能会误检 |
示例：
```python
checkbox_config = {
    "checkbox_enable": True, # 是否识别复选框，默认不识别，基于opencv，有可能会误检
}
```

#### 7、image_config 图片提取参数说明如下：
（版面识别元素为图片的配置）

|  参数名   |   说明   |  默认值  |                    备注                     |
| :-------: |:------:|:-----:|:-----------------------------------------:|
| extract_original_image |  是否提取原始图片  | False | 使用 pypdfium2 提取原始图片。截图可能导致清晰度降低和边界丢失，默认关闭 |
| extract_original_image_iou_thresh |  原始图片和版面识别的图片，bbox重叠度  |  0.9  |  |
| ocr_enable | 是否提取图片内文字 | False | 适用于原版 Python 的文字版和扫描版 PDF。近整页的扫描底图仍走正文识别。 |

通过 `RapidDoc(image_config={"ocr_enable": True})` 开启图片文字提取。有识别结果时，多模态 Markdown 会在对应图片下方输出标题为 `text_image` 的折叠区，结构化结果会在对应图片中保存 `image_text`。图中文字按行输出，同行从左到右排列。图注单独保留。

直接使用底层接口时，把同一份 `image_config` 传给 `pipeline_doc_analyze` 和 `pipeline_result_to_middle_json`。图片 OCR 在分析阶段执行。
示例：
```python
from rapid_doc.backend.pipeline.model_json_to_middle_json import result_to_middle_json as pipeline_result_to_middle_json
image_config = {
    "ocr_enable": True, # 提取图片内文字，默认 False
    "extract_original_image": True, # 是否提取原始图片（使用 pypdfium2 提取原始图片。截图可能导致清晰度降低和边界丢失，默认关闭）
    "extract_original_image_iou_thresh": 0.5, # 原始图片和版面识别的图片，bbox重叠度，默认0.9
}
middle_json = pipeline_result_to_middle_json(model_list, images_list, pdf_dict, image_writer, _lang, _ocr_enable, p_formula_enable, ocr_config=ocr_config, image_config=image_config)
```

### Office 原生解析

doc/docx、xls/xlsx（含 xlsm）、ppt/pptx 统一使用内置解析器，支持路径、bytes、二进制流、URL 和批处理。已有扩展名用作分派依据；无扩展名时优先识别 OOXML/OLE 结构。不会自动调用 LibreOffice 转为新版 Office。旧 converter、标签字符串 spans、fasttext 接口和 docvortex extra 已删除。

DOC 按节分页，XLS 按可见工作表分页，PPT 按幻灯片分页。解析器不恢复 Word 的打印分页，也不重新计算 Excel 公式。文件加密、损坏、缺失必要内容或超出资源限制时，解析器会报错。相关测试见 [Python Office 同步记录](archive/migration/2026-10-30-python-office-068-update.md)。
