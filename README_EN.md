<p align="center">
  <img src="docs/assets/rapiddoc.svg" width="320" alt="RapidDoc">
</p>

<p align="center"><strong>Lightweight, fast document parsing</strong></p>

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
  <a href="README.md">中文</a> · <a href="README_EN.md">English</a> · <a href="https://hzkitty.com/rapiddoc/">Website</a> · <a href="https://hzkitty.com/playground/">Live Demo</a> · <a href="demo/demo.py">Examples</a> · <a href="docs/analyze_param.md">Parameters</a> · <a href="CHANGELOG.md">Changelog</a> · <a href="https://gitee.com/hzkitty/KittyDoc">Gitee</a>
</p>

## Introduction

**Python 0.9.15 · Native SDK 0.1.3**

The Python package fixes a formula recognition startup error with `tokenizers` 1.x. Upgrade RapidDoc without downgrading `tokenizers`. See the [changelog](CHANGELOG.md).

RapidDoc adjusts document concurrency to CPU capacity, available RAM and free CUDA memory. Under memory pressure, Python can use the system temporary directory for page pixels while keeping the same cross-page processing window. See the [resource settings](docs/analyze_param.md).

RapidDoc is a lightweight open-source document parser built on [MinerU](https://github.com/opendatalab/MinerU). It converts PDFs and Office documents to **Markdown and JSON**.

The PDF pipeline analyzes layout, recognizes text and formulas, reconstructs tables and restores reading order. The default models run on ONNX Runtime with CPU, CUDA, DirectML or WebGPU.

## Features

- **Digital and scanned PDFs** · Extract embedded text or use [RapidOCR](https://github.com/RapidAI/RapidOCR) to read scans and images.
- **Multi-column documents** · Recover reading order across headings, paragraphs, figures and captions.
- **Formulas and tables** · Convert inline and display equations to LaTeX and recover merged cells in ruled and borderless tables.
- **Native Office parsing** · Read DOC/DOCX, XLS/XLSX and PPT/PPTX directly without LibreOffice or model inference.

## Choose an Engine and Language SDK

`rapid-doc` is the native Python implementation. The Python package `rapid-doc-rust` and the Java, Go and Node.js bindings share the Rust engine and can be installed independently.

| Interface | Package / import name | Usage |
| --- | --- | --- |
| Native Python | `rapid-doc` / `rapid_doc` | [Quick start](#quick-start) |
| Python binding to Rust | `rapid-doc-rust` / `rapid_doc_rust` | [Python SDK](bindings/python/README.md) |
| Rust | `rapiddoc` | [Rust SDK](rust/rapiddoc/README.md) |
| Java | `io.github.rapidai:rapid-doc` | [Java SDK](bindings/java/README.md) |
| Go | `github.com/RapidAI/RapidDoc/bindings/go` | [Go SDK](bindings/go/README.md) |
| Node.js / TypeScript | `rapid-doc` on npm | [Node.js SDK](bindings/node/README.md) |

Rust, Java, Go and Node.js applications run independently of Python. See the SDK guides for platform requirements and the [Rust model guide](docs/rust-models.md) for supported options.

The [browser SDK (Alpha)](bindings/wasm/README.md) runs Office conversion, image OCR and PDF processing locally in the browser. Build it from source using the linked guide and supply model weights separately. The browser package is not yet published on npm.

## Quick Start

For the native Python package `rapid-doc`, choose one installation option in a fresh Python 3.10–3.14 environment.

| Environment | Install |
| --- | --- |
| CPU | `pip install "rapid-doc[cpu]"` |
| NVIDIA CUDA | `pip install "rapid-doc[gpu]"` |
| Intel OpenVINO EP (Python) | `pip install "rapid-doc[openvino]"` |
| Automatic device selection | `pip install "rapid-doc[auto]"` |

CPU, CUDA and DirectML packages share the `onnxruntime` import. Install one per environment. For NVIDIA GPUs, check the [CUDA and cuDNN requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements).

### Parse a single file

Replace `document.pdf` with your file path. RapidDoc downloads the required models on first use and writes the results to `output`.

```python
from rapid_doc import RapidDoc

engine = RapidDoc()
result = engine("document.pdf", output_dir="output")
print(result.markdown)
```

### Process PDFs and Office files together

Reuse the engine above and pass a list to get results in input order. These sample paths are relative to the repository root.

```python
files = ["demo/pdfs/示例1-论文模板.pdf", "demo/docx/test.docx"]
outputs = engine(files, output_dir="output")
for path, output in zip(files, outputs):
    print(path, output.markdown)
```

### Install from source

```bash
git clone https://github.com/RapidAI/RapidDoc.git
cd RapidDoc
pip install -e ".[auto]"
```

Replace `auto` with `cpu` or `gpu` as needed. Run the examples from the repository root after installation. See the [parameter reference](docs/analyze_param.md) for configuration options.

- `python demo.py` runs the [single-file example](demo.py) and saves Markdown and PDFs with layout and text boxes to `output/`.
- `python demo.py --batch` reuses one engine for eight samples and prints the time per file, excluding engine initialization.
- `python demo/demo.py` runs the [batch example](demo/demo.py) on five files, draws layout and text boxes for PDFs and images, and saves the results to `demo/output/`. Pass file paths after the command to replace the sample list.
- Python and the Rust binding default to `RapidDoc(max_workers="auto")(files)`. Available resources determine the worker count and document submission batch size. Pass a positive integer to set the worker count explicitly. Results stay in input order, and OCR and formula inputs stay within each document.

## Device selection and GPU acceleration

The native Python engine checks CUDA, DirectML, WebGPU, an installed OpenVINO plugin (GPU then CPU), and CPU in that order. In auto mode, it compares DirectML, WebGPU or OpenVINO output and latency with CPU on first use and caches the decision per model. Rust SDKs default to CPU.

To select a device, set `RAPID_DOC_DEVICE_MODE` before importing `rapid_doc`. This example selects the first NVIDIA GPU.

```python
import os

os.environ["RAPID_DOC_DEVICE_MODE"] = "cuda:0"

from rapid_doc import RapidDoc

engine = RapidDoc()
```

Other device options include `cpu`, `dml:0` and `webgpu`. See [Python inference settings](docs/python-inference.md) for platform support and calibration.

## Standalone image models

Use `RapidOCR`, `RapidLayout`, `RapidTable`, `RapidFormula`, `RapidSeal` or `RapidOrientation` from `rapid_doc` or `rapid_doc_rust`. A list of images returns a list of results in input order. OCR uses XYCut++ by default. Pass `reading_order=False` to preserve engine order.

```python
from rapid_doc import RapidOCR

result = RapidOCR()("demo/images/columns.png")
result.to_text("ocr.txt")
result.to_json("ocr.json")
result.vis("ocr.png")  # Use ocr.svg with rapid_doc_rust.
```

Run `python demo/demo_models.py` from the repository root to try [all six examples](demo/demo_models.py) with the [included images](demo/images). Results go to `demo/output/models/`. See the [image model SDK guide (Chinese)](docs/image-models.md) for configuration and result fields.

## PDF models and parsing modes

| Task | Default model | Capabilities and alternatives |
| --- | --- | --- |
| Layout | PP-DocLayoutV4 | Detects polygonal regions, predicts reading order and corrects page orientation. V2 and V3 are also available. |
| OCR | PP-OCRv6 Small | Reads body text and table cells. Detection and recognition models are configurable. |
| [Formulas](docs/rapidformula.md) | RapidFormula-M | Produces LaTeX. The PP-FormulaNet_plus family is also available. |
| [Tables](docs/lynxtsr.md) | LynxTSR | Recovers rows, columns and merged cells. Alternatives include SLANet and Table Transformer. |

### Native parsing for digital PDFs

For PDFs with embedded text, DocVortex can recover layout and tables from page objects. Scanned pages and pages where rule-based parsing fails fall back to the configured layout model.

```python
from rapid_doc import RapidDoc

parser = RapidDoc(
    layout_config={"model_type": "pp_doclayoutv4", "docvortex_mode": "rule"},
    table_config={"rule_table_engine": "docvortex"},
)
result = parser("document.pdf", output_dir="output")
```

`docvortex_mode` defaults to `off`. Select `rule_plus_s` to also locate formulas, equation numbers and seals.

## Model downloads and deployment

Python and Rust share `~/.cache/rapid_doc/models` by default. For offline use, set `RAPID_MODELS_DIR`, run `python -m rapid_doc.utils.models_download_utils` while online, then copy the directory to the target machine. Docker prefetches models during the build.

```bash
docker pull hzkitty/rapid-doc:0.9.15
```

Docker Auto tag `0.9.15` reuses the `0.9.14` image with `rapid-doc 0.9.14` and `tokenizers 0.22.2`. To follow the latest Auto release, run `docker pull hzkitty/rapid-doc:latest`.

To use the OpenVINO plugin with the default Python ONNX Runtime engine, set `RAPID_DOC_DEVICE_MODE` to `openvino:cpu`, `openvino:gpu` or `openvino:npu`. The plugin requires ONNX Runtime 1.23 or later. GPU and NPU support depends on the model and driver. Dynamic OCR shapes may be unsupported on NPU. The `auto` extra does not install the plugin. NPU requires explicit selection. `EngineType.OPENVINO` uses the ONNX Runtime plugin and accepts ONNX models only.

- Downloads · [RapidDoc](https://www.modelscope.cn/models/RapidAI/RapidDoc) · [RapidOCR](https://www.modelscope.cn/models/RapidAI/RapidOCR) · [RapidTable](https://www.modelscope.cn/models/RapidAI/RapidTable)
- Deployment · [Docker](docker/README.md) · [FastAPI](docker/README_API.md) · [Docker Hub](https://hub.docker.com/r/hzkitty/rapid-doc)

## Benchmark

On December 26, 2026, both engines successfully parsed all 1,651 PDF pages in OmniDocBench v1.6 using default settings. Each run had exclusive use of the same RTX 4090. Times exclude scoring with the official notebook.

| Engine | Overall↑ | TextEdit↓ | FormulaCDM↑ | TableTEDS↑ | TableTEDS-S↑ | Read OrderEdit↓ | Parse time ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust | **93.5105** | 0.04569 | 95.0528 | 90.0471 | 95.0271 | 0.12648 | 1,038.80 s |
| Python | **93.4689** | 0.04586 | 95.0528 | 89.9398 | 95.0272 | 0.12632 | 1,278.26 s |

[Evaluation details](evaluation/omnidocbench/README.md#v4--lynxtsr-全量评测) · [Full comparison](evaluation/omnidocbench/comparison.md) · [AnyDoc / pdf-inspector](docs/benchmarks/firecrawl.md)

<details>
<summary>Show all 33 OmniDocBench results</summary>

The table combines published scores with RapidDoc’s own measurements. Higher is better for ↑ and lower is better for ↓.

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

## Acknowledgements

- [MinerU](https://github.com/opendatalab/MinerU)
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
- [RapidOCR](https://github.com/RapidAI/RapidOCR)
- [LynxTSR](https://github.com/torvexlabs/lynxtsr)

## Community

- [LINUX DO](https://linux.do/)

## Star History

<a href="https://www.star-history.com/?repos=RapidAI%2FRapidDoc&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/image?repos=RapidAI/RapidDoc&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/image?repos=RapidAI/RapidDoc&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/image?repos=RapidAI/RapidDoc&type=date&legend=top-left" />
 </picture>
</a>

## License

This project is released under the [Apache 2.0 license](LICENSE).
