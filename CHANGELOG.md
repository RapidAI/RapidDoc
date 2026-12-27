# Changelog

## 0.9.15 · Python

- 修复 `tokenizers` 1.x 移除 `Tokenizer.from_buffer` 后，RapidFormula 初始化失败并中断文档解析的问题。保留对 0.x 的支持，已用 0.13.2、0.22.2 和 1.0.1 验证公式识别。
- Gradio 改用公开的 `RapidDoc()` 接口，保留 PDF 标注、Office 原文件预览和 ZIP 下载。下载包不再包含 `_model.json` 和 Office 的 `_content_list_v2.json`。原 CLI 的导出行为不变。
- 在 Linux AMD64 和 ARM64 的通用 wheel 发布检查中加入公式图片识别测试。
- 本次仅更新 Python 主包。原生 SDK 和各语言绑定仍为 0.1.3，Docker Auto 新增 `0.9.15` 和 `latest` 标签，发布时均指向原有的 `0.9.14` 双架构镜像。

## 0.9.14 · Native SDK 0.1.3

- Python 和 Rust 按 CPU、内存和 CUDA 显存自动选择文档并发数和提交批量。支持手动指定 `max_workers`，多文件结果按输入顺序返回。
- Python 在低内存下减少 PDF 渲染进程间的图片复制，按需用临时文件映射页面像素，分段释放单图 OCR 检测的裁剪图。保留原有识别批次和跨页表格合并范围。长文档需要足够的临时磁盘空间。
- 改进 PDF 原生公式与视觉识别的选择、LaTeX 修复、倾斜页面坐标还原、印章与正文分离、表格标题归属及跨页合并。默认表格模型继续使用 LynxTSR。
- 改进 DOC 和 DOCX 分页及注音处理，同步浏览器 Office 测试的原生参考结果。

### 调度回归

在同一台服务器上测试 6 份 PDF，共 136 页，其中包含 100 页财报和 32 页扫描文档。4 核、8 GiB 容器中，修正自动调度前后 Python 从 145.15 秒降至 133.04 秒，Rust Python 绑定从 145.45 秒降至 117.49 秒。4 GiB 下 Python 从内存不足变为完成全部样本。各环境与对应实现的可运行基线逐文件比较，Markdown、中间 JSON、内容列表和图片摘要一致。这组数据只反映此次调度调整，不代表与上一发行版的精度差异。

## 0.9.13

### OmniDocBench（v1.6_full）评测

0.9.13 默认使用 RapidFormula-M，原版可通过 `formula_config={"model_type": "pp_formulanet_plus_m"}` 选择。下表使用 2026-12-18 的 Rust + CUDA 全量记录，解析 1,651 页 PDF 用时 1,353.97 秒。 [全量评分](evaluation/omnidocbench/results/overall_full_v4_lynxtsr_rust_rapidformula_20261218.csv)

| RapidDoc 版本 | Overall ↑ | TextEdit ↓ | FormulaCDM ↑ | TableTEDS ↑ | TableTEDS-S ↑ | Read OrderEdit ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.9.12 | 90.479 | 0.047 | 94.342 | 81.797 | 88.433 | 0.135 |
| **0.9.13** | **93.509** | **0.046** | **95.051** | **90.048** | **95.027** | **0.126** |
| 较上版变化 | +2.927 | −0.001 | +0.523 | +8.155 | +6.594 | −0.008 |

### 升级注意事项

- 默认版面模型改为 PP-DocLayoutV4，默认表格模型改为 LynxTSR。

### 文档解析

- 新增长页 PDF 和长图分页预处理。支持矢量切分、条带渲染及整页扫描图无损切分，切分后可逐页选择解析方式。详见[长页 PDF 预处理](docs/analyze_param.md#长页-pdf-预处理)。
- 改善双栏论文阅读顺序、跨页段落衔接、图表标题分组和扫描页正文恢复，减少表格被误识别为柱状图的情况。
- 改进原生 PDF 的嵌入字体、符号和缺失字符恢复，补充原生公式版面诊断。
- 改进 Word 字体、列表编号、表格和公式解析，优化 Excel 批注、单元格图片处理及 Office 文档资源占用。

### 表格、OCR 与公式

- 改进表格裁图边界、缺失行恢复、跨单元格文字重识别和备选模型选择。
- 对竖向文字框集中的表格放宽 OCR 复核门槛，减少裁图边界微小变化造成的方向漏判。
- 减少相邻文字行被误合并和公式编号丢失，改进裁切不完整的公式恢复及重复解码重试。
- 支持 PaddleOCR-VL 1.8，可通过 `PADDLEOCRVL_VERSION=v1.8` 匹配服务版本。

### 推理与安装

- 使用支持 CUDA 的 NVIDIA 显卡时，推荐安装 `rapid-doc[gpu]`，推理通常比 WebGPU 更快。
- 新增 `rapid-doc[auto]`，按平台使用 DirectML、WebGPU 或 CPU。WebGPU 支持更多厂商的独显和核显，无需安装 CUDA。
- 按模型校准推理设备并缓存结果。自动模式下加速设备初始化失败时回退到 CPU。
- 优化 PP-DocLayoutV4 的批量输入与后处理，减少公式预处理中的内存复制。
- 恢复发布不含原生 CUDA 算子的通用 wheel（`py3-none-any`），保留 Windows 和 Linux x64 平台包。
- Docker CPU 镜像支持构建 `linux/amd64` 和 `linux/arm64` 两种架构（[#57](https://github.com/RapidAI/RapidDoc/issues/57)）。

## Native SDK 0.1.2

- Rust、Python 绑定、Java、Go 和 Node.js 新增 DirectML、WebGPU 支持。默认使用 CPU，设置 `device="auto"` 可自动选择设备，按模型校准并在加速初始化失败时回退到 CPU。
- Rust、Java、Go 和 Node.js 的 Windows x64 平台包集成 DirectML，Linux x64/ARM64、Windows ARM64 和 macOS ARM64 平台包集成 WebGPU。macOS Intel 使用 CPU，CUDA 单独分发。
- Python 绑定可安装 `rapid-doc-rust[auto]`，按平台选择运行库。

## Native SDK 0.1.1

- 新增 Linux ARM64（glibc）与 Windows ARM64 CPU 构建和跨绑定安装验证。
- Linux/macOS ORT 运行库去重，保留 provider、许可证及必要来源记录；Linux Node 平台包实测减少约 27%。
- Windows x64 npm 平台包改为 `@hzkitty/rapid-doc-win32-x64`，主包仍为 `rapid-doc`。
- 补充 Python PyPI 描述、npm 平台 README，以及 Node/Rust 的中英文文档。
- Java ORT 使用独立打包版本 `1.23.2-rapiddoc.1`，原生 ORT 仍为 1.23.2。
- 原 Python `rapid-doc` 保持 0.9.12；未修改的 vendored Rust crate 保持已有版本。

## 0.9.12

原 Python `rapid-doc` 发布版本。

- 同步 DocVortex 0.6.13～0.6.15 的 PDF 表格字体框、跨页表格边界和相关文字处理修复。
- 保留原 Python API、模型配置和 Office 解析入口。
- 完成发布前的 PDF、Office 和表格回归检查。

## 0.1.0

首个共享 Rust 引擎及 Python、Java、Go、Node.js 绑定版本。各渠道发布状态见 [README](README.md#选择解析引擎与语言-sdk)，部分渠道尚在完成首次发布。

- 同步 DocVortex 0.6.13～0.6.15 的相关 PDF 和跨页表格修复。
- Python PDF 表格增加 inflated glyph 墨迹校准，降低字体布局框过高导致的错误合行。
- 跨页 HTML 表格合并复用正文边界规则，保留行内样式、链接和原始 HTML 节点。
- Rust PDFium 对超出 OpenType 合法范围的字重值归一为未知，避免异常字重参与标题和粗体判定。
- Rust、Python、Java、Go、Node.js 使用统一的输入适配和 PDF/Office 解析核心。
- 通过发布前的 Python、Rust、Java、Go、Node.js 回归检查。
- 新增 macOS 14+ Intel x64 / Apple Silicon ARM64 CPU 包；四个平台通过安装、CPU ONNX 推理和七格式跨绑定一致性检查。

已知限制是 Rust 侧尚未完整读取嵌入字体的 OS/2 字重表。当前会拒绝异常字重估算，完整字体证据恢复留待后续版本。
