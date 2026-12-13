# Changelog

## 0.9.13

### 升级注意事项

- 默认版面模型由 PP-DocLayoutV3 更新为 PP-DocLayoutV4，默认表格模型由 UNet + SLANet Plus 更新为 LynxTSR。离线部署请提前准备新权重。需要继续使用原模型组合时，指定 `layout_config={"model_type": "pp_doclayoutv3"}` 和 `table_config={"model_type": "unet_slanet_plus"}`。
- 移除 SLANet-1M。原配置中的 `slanet_1m`、`unet_slanet_1m` 可分别改用 `slanet_plus`、`unet_slanet_plus`，也可移除配置使用默认模型。

### 文档解析

- 新增长页 PDF 和长图分页预处理。支持矢量切分、条带渲染及整页扫描图无损切分，切分后可逐页选择解析方式。详见[长页 PDF 预处理](docs/analyze_param.md#长页-pdf-预处理)。
- 改善双栏论文阅读顺序、跨页段落衔接、图表标题分组和扫描页正文恢复，减少表格被误识别为柱状图的情况。
- 改进原生 PDF 的嵌入字体、符号和缺失字符恢复，补充原生公式版面诊断。
- 改进 Word 字体、列表编号、表格和公式解析，优化 Excel 批注、单元格图片处理及 Office 文档资源占用。

### 表格、OCR 与公式

- 新增 LynxTSR、UNet + Table Transformer 组合和可选的 `rapid-doc[img2table]` 后端。改进表格裁图边界、缺失行恢复、跨单元格文字重识别和备选模型选择。
- 对竖向文字框集中的表格放宽 OCR 复核门槛，减少裁图边界微小变化造成的方向漏判。
- 减少相邻文字行被误合并和公式编号丢失，改进裁切不完整的公式恢复及重复解码重试。
- 支持 PaddleOCR-VL 1.8，可通过 `PADDLEOCRVL_VERSION=v1.8` 匹配服务版本。

### 推理与安装

- Python 新增 `rapid-doc[auto]`，可按平台使用 DirectML、WebGPU 或 CPU。CUDA 用户继续安装 `rapid-doc[gpu]`。
- 按模型校准推理设备并缓存结果。自动模式下加速设备初始化失败时回退到 CPU。
- 优化 PP-DocLayoutV4 的批量输入与后处理，减少公式预处理中的内存复制。
- 提供不含原生 CUDA 算子的通用 wheel，保留 Windows 和 Linux x64 平台包。Docker 构建改用通用 wheel。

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
