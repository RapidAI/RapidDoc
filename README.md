<p align="center">
  <img src="docs/assets/rapiddoc.svg" width="320" alt="RapidDoc">
</p>

<p align="center"><strong>轻量、高效的文档解析框架</strong></p>

<p align="center">
  <a href="https://github.com/RapidAI/RapidDoc/stargazers"><img src="https://img.shields.io/github/stars/RapidAI/RapidDoc?style=flat&amp;logo=github&amp;label=Stars&amp;color=2672df" alt="GitHub Stars"></a>
  <a href="https://pypi.org/project/rapid-doc/"><img src="https://img.shields.io/pypi/v/rapid-doc?logo=pypi&amp;logoColor=white&amp;label=PyPI" alt="PyPI"></a>
  <a href="https://pypi.org/project/rapid-doc/"><img src="https://img.shields.io/pypi/pyversions/rapid-doc?logo=python&amp;logoColor=white" alt="Python versions"></a>
  <br>
  <a href="https://crates.io/crates/rapiddoc"><img src="https://img.shields.io/crates/v/rapiddoc?logo=rust&amp;color=c05c32" alt="crates.io"></a>
  <a href="https://central.sonatype.com/artifact/io.github.rapidai/rapid-doc"><img src="https://img.shields.io/maven-central/v/io.github.rapidai/rapid-doc?label=Java&amp;color=2672df" alt="Java SDK on Maven Central"></a>
  <a href="https://pkg.go.dev/github.com/RapidAI/RapidDoc/bindings/go"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fproxy.golang.org%2Fgithub.com%2F%21rapid%21a%21i%2F%21rapid%21doc%2Fbindings%2Fgo%2F%40latest&amp;query=%24.Version&amp;label=Go&amp;color=008ead&amp;logo=go&amp;logoColor=white" alt="Go SDK"></a>
  <a href="https://www.npmjs.com/package/rapid-doc"><img src="https://img.shields.io/npm/v/rapid-doc?logo=npm&amp;color=c93434" alt="npm"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-07886f" alt="Apache 2.0"></a>
  <a href="https://www.modelscope.cn/studios/RapidAI/RapidDoc"><img src="https://img.shields.io/badge/ModelScope-Demo-624aff" alt="ModelScope Demo"></a>
</p>

<p align="center">
  <a href="README.md">中文</a> · <a href="README_EN.md">English</a> · <a href="https://hzkitty.com/rapiddoc/">项目官网</a> · <a href="https://hzkitty.com/playground/">在线体验</a> · <a href="demo/demo.py">代码示例</a> · <a href="docs/analyze_param.md">参数说明</a> · <a href="CHANGELOG.md">更新日志</a> · <a href="https://gitee.com/hzkitty/KittyDoc">Gitee</a>
</p>

## 😺 项目介绍

**Python 0.9.15 · 原生 SDK 0.1.3**

Python 主包修复了安装 `tokenizers` 1.x 后公式识别初始化失败的问题。已有环境可直接升级，无需手动降级 `tokenizers`。详见[变更记录](CHANGELOG.md)。

RapidDoc 支持根据 CPU、内存和 CUDA 显存自动调整多文档并发。Python 在低内存下可借用系统临时目录保存页面像素，保留原来的跨页处理范围。详见[资源配置](docs/analyze_param.md#文档并发与流水线)。

RapidDoc 是一个基于 [MinerU](https://github.com/opendatalab/MinerU) 开发的轻量级开源文档解析框架，可将 PDF 和 Office 文档转换为 **Markdown 和 JSON**。

PDF 解析采用 Pipeline 架构，集成版面分析、文字识别、公式识别、表格结构恢复和阅读顺序重建。默认模型基于 ONNX Runtime 推理，支持 CPU、CUDA、DirectML 和 WebGPU。

## 👏 项目特点

- **电子版与扫描版 PDF** · 可直接提取 PDF 文本层，也可通过 [RapidOCR](https://github.com/RapidAI/RapidOCR) 识别扫描页和图片中的文字。
- **多栏文档** · 根据版面区域恢复阅读顺序，保留标题、正文、图片和图注之间的关系。
- **公式与表格** · 将行内公式和独立公式转换为 LaTeX，识别有线表格、无线表格及合并单元格。
- **Office 原生解析** · 直接读取 DOC/DOCX、XLS/XLSX 和 PPT/PPTX，无需安装 LibreOffice 或加载识别模型。

## 选择解析引擎与语言 SDK

`rapid-doc` 是 Python 原生实现。`rapid-doc-rust`、Java、Go 和 Node.js 绑定共用 Rust 引擎，可独立安装。

| 使用方式 | 包名 / 引入名 | 使用文档 |
| --- | --- | --- |
| Python 原生 | `rapid-doc` / `rapid_doc` | [安装与使用](#快速上手) |
| Rust 引擎的 Python 绑定 | `rapid-doc-rust` / `rapid_doc_rust` | [Python SDK](bindings/python/README.md) |
| Rust | `rapiddoc` | [Rust SDK](rust/rapiddoc/README.md) |
| Java | `io.github.rapidai:rapid-doc` | [Java SDK](bindings/java/README.md) |
| Go | `github.com/RapidAI/RapidDoc/bindings/go` | [Go SDK](bindings/go/README.md) |
| Node.js / TypeScript | `rapid-doc`（npm） | [Node.js SDK](bindings/node/README.md) |

Rust、Java、Go 和 Node.js 应用可直接使用原生运行库。各平台依赖和支持的模型见对应 SDK 文档及 [Rust 模型配置](docs/rust-models.md)。

[浏览器 SDK（Alpha）](bindings/wasm/README.md) 支持在浏览器本地解析 Office 文件、识别图片文字和处理 PDF。源码随仓库提供，需按指南在本地构建。浏览器包暂未发布到 npm，模型权重需单独准备。

## 快速上手

以下示例使用 Python 原生包 `rapid-doc`。请在 Python 3.10–3.14 的独立环境中任选一种安装方式。

| 运行环境 | 安装命令 |
| --- | --- |
| CPU | `pip install "rapid-doc[cpu]"` |
| NVIDIA CUDA | `pip install "rapid-doc[gpu]"` |
| Intel OpenVINO EP（Python） | `pip install "rapid-doc[openvino]"` |
| 跨平台自动选择 | `pip install "rapid-doc[auto]"` |

CPU、CUDA 和 DirectML 发行包共用 `onnxruntime` 导入名，每个环境只安装一种。使用 NVIDIA 显卡时，请核对 [CUDA 和 cuDNN 版本要求](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements)。

### 解析单个文件

把 `document.pdf` 换成自己的文件路径。首次运行会自动下载所需模型，解析结果写入 `output` 目录。

```python
from rapid_doc import RapidDoc

engine = RapidDoc()
result = engine("document.pdf", output_dir="output")
print(result.markdown)
```

### 批量解析 PDF 和 Office 文档

复用上面的 `engine`，传入文件列表即可按输入顺序获取结果。在仓库根目录可以直接运行以下示例。

```python
files = ["demo/pdfs/示例1-论文模板.pdf", "demo/docx/test.docx"]
outputs = engine(files, output_dir="output")
for path, output in zip(files, outputs):
    print(path, output.markdown)
```

Python 和 Rust 绑定默认通过 `RapidDoc(max_workers="auto")(files)` 按可用资源选择文档并发数和提交批量，按输入顺序返回。可传入正整数固定并发数。不同文件的 OCR 和公式不会混批。详见[并发参数](docs/analyze_param.md#文档并发与流水线)。

### 从源码安装

```bash
git clone https://github.com/RapidAI/RapidDoc.git
cd RapidDoc
pip install -e ".[auto]"
```

按需将 `auto` 替换为 `cpu` 或 `gpu`。安装后可在仓库根目录运行以下示例，更多配置见[参数说明](docs/analyze_param.md)。

- `python demo.py` 运行[单文件示例](demo.py)，将 Markdown 和标出版面框、文本框的 PDF 保存到 `output/`。
- `python demo.py --batch` 复用同一个引擎，逐个解析 8 个示例并打印每个文件的耗时（不含引擎初始化）。
- `python demo/demo.py` 运行[批量示例](demo/demo.py)，解析 5 个样本，并为 PDF 和图片绘制版面框和文本行框。结果写入 `demo/output/`。也可以在命令后追加多个文件路径，替换默认样本。

## 设备选择与 GPU 加速

Python 默认依次检查 CUDA、DirectML、WebGPU、已安装的 OpenVINO 插件和 CPU。自动选中 DirectML、WebGPU 或 OpenVINO 时，首次运行会与 CPU 对比输出和耗时，按模型缓存选择结果。Rust SDK 默认使用 CPU。

如需固定设备，在导入 `rapid_doc` 前设置 `RAPID_DOC_DEVICE_MODE`。以下示例使用第一张 NVIDIA 显卡。

```python
import os

os.environ["RAPID_DOC_DEVICE_MODE"] = "cuda:0"

from rapid_doc import RapidDoc

engine = RapidDoc()
```

也可指定 `cpu`、`dml:0` 或 `webgpu`。各平台安装与校准说明见 [Python 推理配置](docs/python-inference.md)。

## 单图与批量模型识别

从仓库根目录运行 `python demo/demo_models.py`，即可用[自带样图](demo/images)体验 OCR、版面、表格、公式、印章和方向识别。结果写入 `demo/output/models/`。OCR 默认使用 XYCut++ 阅读顺序。

[六个模型的独立示例](demo/demo_models.py) · [Python 与 Rust 模型级 SDK、可视化和结果导出](docs/image-models.md)

## PDF 模型与解析模式

| 模块 | 默认模型 | 功能与选型 |
| --- | --- | --- |
| 版面分析 | PP-DocLayoutV4 | 支持异形区域、阅读顺序和页面方向校正，也可选择 V2 或 V3。 |
| 文字识别 | PP-OCRv6 Small | 识别正文及表格单元格中的文字，支持配置检测与识别模型。 |
| [公式识别](docs/rapidformula.md) | RapidFormula-M | 输出 LaTeX，也可选择 PP-FormulaNet_plus 系列。 |
| [表格识别](docs/lynxtsr.md) | LynxTSR | 恢复行列和合并单元格，也可选择 SLANet 或 Table Transformer。 |

### 电子版 PDF 快速解析

对于带文本层的 PDF，可用内置 DocVortex 从页面对象恢复版面和表格。混合文档中的扫描页或规则解析失败的页面会回退到指定的版面模型。

```python
from rapid_doc import RapidDoc

parser = RapidDoc(
    layout_config={"model_type": "pp_doclayoutv4", "docvortex_mode": "rule"},
    table_config={"rule_table_engine": "docvortex"},
)
result = parser("document.pdf", output_dir="output")
```

`docvortex_mode` 默认为 `off`。需要补充定位公式、公式编号和印章时，可使用 `rule_plus_s`。

## 模型下载与部署

Python 和 Rust 共用模型缓存，默认目录为 `~/.cache/rapid_doc/models`。离线部署时，先设置 `RAPID_MODELS_DIR`，在联网环境执行 `python -m rapid_doc.utils.models_download_utils` 预下载默认模型，再把目录复制到目标机器。Docker 镜像在构建时预下载。

```bash
docker pull hzkitty/rapid-doc:0.9.15
```

Docker Auto 的 `0.9.15` 标签复用 `0.9.14` 镜像，容器内为 `rapid-doc 0.9.14` 和 `tokenizers 0.22.2`。如需跟随最新 Auto 版本，可运行 `docker pull hzkitty/rapid-doc:latest`。

Python 可设置 `RAPID_DOC_DEVICE_MODE=openvino:cpu`、`openvino:gpu` 或 `openvino:npu`。插件需要 ONNX Runtime 1.23 或更高版本。`[auto]` 不安装该插件，自动选设备时只考虑插件报告的 GPU 和 CPU。NPU 需要显式指定，可能无法编译动态尺寸的 OCR 模型。`EngineType.OPENVINO` 也使用 ONNX Runtime 插件，仅支持 ONNX 模型。

- 模型下载 · [RapidDoc](https://www.modelscope.cn/models/RapidAI/RapidDoc) · [RapidOCR](https://www.modelscope.cn/models/RapidAI/RapidOCR) · [RapidTable](https://www.modelscope.cn/models/RapidAI/RapidTable)
- 部署 · [Docker](docker/README.md) · [FastAPI](docker/README_API.md) · [Docker Hub](https://hub.docker.com/r/hzkitty/rapid-doc)

## 基准测试结果

2026-12-26，使用默认配置解析 OmniDocBench v1.6 全部 1,651 页 PDF，按官方 Notebook 评分。两端分别独占同一张 RTX 4090，均成功解析全部页面。耗时不含评分。

| 引擎 | Overall↑ | TextEdit↓ | FormulaCDM↑ | TableTEDS↑ | TableTEDS-S↑ | Read OrderEdit↓ | 解析耗时 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust | **93.5105** | 0.04569 | 95.0528 | 90.0471 | 95.0271 | 0.12648 | 1,038.80 s |
| Python | **93.4689** | 0.04586 | 95.0528 | 89.9398 | 95.0272 | 0.12632 | 1,278.26 s |

[评测详情](evaluation/omnidocbench/README.md#v4--lynxtsr-全量评测) · [完整对比](evaluation/omnidocbench/comparison.md) · [AnyDoc / pdf-inspector](docs/benchmarks/firecrawl.md)

<details>
<summary>展开 OmniDocBench 完整对比表（33 组结果）</summary>

下表汇总各项目的公开成绩与 RapidDoc 的自测成绩。↑ 表示越高越好，↓ 表示越低越好。

| Model | Method | Size | Overall↑ | Text<sup>Edit</sup>↓ | Formula<sup>CDM</sup>↑ | Table<sup>TEDS</sup>↑ | Table<sup>TEDS-S</sup>↑ | Read Order<sup>Edit</sup>↓ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MinerU2.5-Pro | Specialized VLMs | 1.2B | 95.75 | 0.036 | 97.45 | 93.42 | 95.92 | 0.120 |
| GLM-OCR | Specialized VLMs | 0.9B | 95.22 | 0.044 | 97.18 | 92.83 | 95.39 | 0.133 |
| PaddleOCR-VL-1.5 | Specialized VLMs | 0.9B | 94.93 | 0.038 | 96.89 | 91.67 | 94.37 | 0.130 |
| PaddleOCR-VL | Specialized VLMs | 0.9B | 94.18 | 0.040 | 95.91 | 90.65 | 93.74 | 0.135 |
| Qianfan-OCR | Specialized VLMs | 4B | 93.90 | 0.04 | 95.08 | 90.53 | 93.31 | 0.13 |
| Youtu-Parsing | Specialized VLMs | 2.5B | 93.74 | 0.044 | 93.63 | 92.02 | 95.00 | 0.116 |
| Ovis2.6-30B-A3B | General VLMs | 30B | 93.70 | 0.035 | 95.17 | 89.44 | 92.40 | 0.135 |
| **RapidDoc** | Pipeline Tools | - | **93.510** | **0.046** | **95.053** | **90.047** | **95.027** | **0.126** |
| Logics-Parsing-v2 | Specialized VLMs | 4B | 93.33 | 0.041 | 95.65 | 88.42 | 91.98 | 0.137 |
| ABot-OCR | Specialized VLMs | 2B | 93.30 | 0.037 | 94.86 | 88.69 | 91.87 | 0.137 |
| FireRed-OCR | Specialized VLMs | 2B | 93.26 | 0.037 | 95.44 | 88.04 | 91.06 | 0.131 |
| RapidDoc (V3) | Pipeline Tools | - | 93.082 | 0.046 | 94.812 | 89.034 | 94.109 | 0.134 |
| MinerU-2.5 | Specialized VLMs | 1.2B | 93.04 | 0.045 | 95.77 | 87.88 | 91.47 | 0.130 |
| Gemini 3 Pro | General VLMs | - | 92.91 | 0.064 | 95.99 | 89.15 | 92.96 | 0.165 |
| Gemini 3 Flash | General VLMs | - | 92.62 | 0.066 | 95.16 | 89.29 | 93.51 | 0.172 |
| dots.ocr | Specialized VLMs | 3B | 90.77 | 0.048 | 89.95 | 87.18 | 90.58 | 0.138 |
| OpenDoc-0.1B | Specialized VLMs | 0.1B | 90.67 | 0.049 | 93.02 | 83.88 | 87.45 | 0.140 |
| DeepSeek-OCR 2 | Specialized VLMs | 3B | 90.25 | 0.050 | 91.84 | 83.89 | 87.75 | 0.144 |
| HunyuanOCR | Specialized VLMs | 1B | 89.95 | 0.088 | 87.68 | 91.01 | 93.23 | 0.171 |
| Qwen3-VL-235B | General VLMs | 235B | 89.78 | 0.063 | 92.55 | 83.07 | 86.75 | 0.166 |
| Dolphin-v2 | Specialized VLMs | 3B | 89.50 | 0.069 | 91.01 | 84.40 | 87.44 | 0.150 |
| OCRVerse | Specialized VLMs | 4B | 88.60 | 0.063 | 89.61 | 82.44 | 86.27 | 0.163 |
| MonkeyOCR-pro-3B | Specialized VLMs | 3B | 88.57 | 0.074 | 88.74 | 84.35 | 88.62 | 0.189 |
| GPT-5.2 | General VLMs | - | 86.59 | 0.114 | 88.21 | 82.95 | 87.93 | 0.193 |
| Dolphin-1.5 | Specialized VLMs | 0.3B | 86.52 | 0.094 | 87.49 | 81.43 | 84.82 | 0.167 |
| MinerU-Pipeline | Pipeline Tools | - | 86.47 | 0.055 | 83.07 | 81.88 | 88.68 | 0.153 |
| olmOCR | Specialized VLMs | 7B | 85.74 | 0.139 | 88.10 | 83.00 | 87.17 | 0.216 |
| Mistral OCR | Specialized VLMs | - | 85.66 | 0.097 | 89.91 | 76.78 | 80.93 | 0.171 |
| Kimi K2.5 | General VLMs | 1T | 84.53 | 0.107 | 83.50 | 80.76 | 84.00 | 0.211 |
| InternVL3.5-241B | General VLMs | 241B | 83.76 | 0.130 | 89.95 | 74.35 | 79.78 | 0.215 |
| Nanonets-OCR-s | Specialized VLMs | 3B | 83.61 | 0.108 | 81.46 | 80.18 | 84.51 | 0.213 |
| POINTS-Reader | Specialized VLMs | 3B | 83.37 | 0.096 | 85.72 | 73.98 | 77.40 | 0.198 |
| Marker | Pipeline Tools | - | 78.44 | 0.157 | 85.24 | 65.77 | 73.24 | 0.243 |

</details>

## 🙏 致谢

- [MinerU](https://github.com/opendatalab/MinerU)
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
- [RapidOCR](https://github.com/RapidAI/RapidOCR)
- [LynxTSR](https://github.com/torvexlabs/lynxtsr)

## 友情链接

- [LINUX DO](https://linux.do/)

## Star History

<a href="https://www.star-history.com/?repos=RapidAI%2FRapidDoc&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/image?repos=RapidAI/RapidDoc&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/image?repos=RapidAI/RapidDoc&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/image?repos=RapidAI/RapidDoc&type=date&legend=top-left" />
 </picture>
</a>

## ⚖️ 开源许可

该项目采用 [Apache 2.0 license](LICENSE) 开源许可证。
