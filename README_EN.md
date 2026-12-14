# RapidDoc - Fast Document Parsing System

[English](README_EN.md) | [中文](README.md)

## Introduction

RapidDoc is a lightweight open-source framework focused on document parsing. It supports OCR, layout analysis, formula recognition, table recognition, reading-order recovery, and conversion from complex documents to Markdown, JSON, Word, and HTML.

RapidDoc also supports native parsing for `docx/doc`, `pptx/ppt`, and `xlsx/xls` files without using neural models.

The project is based on [MinerU](https://github.com/opendatalab/MinerU), with a default pipeline that runs without a vision-language model. It focuses on efficient pipeline-based document parsing and keeps good performance even on CPU.

RapidDoc uses PaddleOCR models by default for OCR, layout analysis, and formula recognition, and LynxTSR for PDF table structure recognition. ONNX Runtime supports CPU, CUDA, DirectML and WebGPU inference. See [device selection](#gpu-inference) for platform support.

RapidDoc also supports custom OCR, formula, and table models by implementing the `CustomBaseModel.batch_predict` method. Integration for the [PaddleOCR-VL](https://www.paddleocr.ai/main/version3.x/pipeline_usage/PaddleOCR-VL.html) series is included.

## Choose an Engine and Language SDK

RapidDoc provides the original Python implementation and a shared Rust engine. The original Python package remains `rapid-doc`. The new Python, Java, Go and Node.js bindings call the same Rust parsing core without installing the original Python package. Rust, Java, Go and Node.js applications do not require Python at runtime.

| Interface | Package / import name | Usage |
| --- | --- | --- |
| Original Python | `rapid-doc` / `rapid_doc` | [Installation](#installation) |
| Python binding to Rust | `rapid-doc-rust` / `rapid_doc_rust` | [Python SDK](bindings/python/README.md) |
| Rust | `rapiddoc` | [Rust SDK](rust/rapiddoc/README.md) |
| Java | `io.github.rapidai:rapid-doc` | [Java SDK](bindings/java/README.md) |
| Go | `github.com/RapidAI/RapidDoc/bindings/go` | [Go SDK](bindings/go/README.md) |
| Node.js / TypeScript | `rapid-doc` on npm | [Node.js SDK](bindings/node/README.md) |

**SDK `0.1.2` release status (2026-12-14):** Python is available on [PyPI](https://pypi.org/project/rapid-doc-rust/0.1.2/), Java on Maven Central, Rust on crates.io, and Go at `v0.1.2`. [Native runtime archives](https://github.com/RapidAI/RapidDoc/releases/tag/sdk-v0.1.2) cover Windows/Linux x64 and ARM64, plus macOS 14+ Intel x64 / Apple Silicon ARM64. Linux requires glibc 2.35+ on x64 and 2.38+ on ARM64. All six npm platform dependencies and the `rapid-doc@0.1.2` root package are published. See the [publishing guide](docs/publishing.md) for current status.

The Rust engine supports PDF, DOC, DOCX, XLS, XLSX, PPT and PPTX, with native Office parsing and ONNX Runtime for PDF model inference. Delivery of PDFium, ORT, GEOS and CUDA operators depends on the language and platform package; deploying a single shared library is insufficient. Missing models can be downloaded automatically or supplied through an existing model directory; see [model configuration](docs/rust-models.md).

Feature parity is not complete. The Rust PDF pipeline supports V2/V3/V4 layout, S/M/L formula models, LynxTSR, UNET/SLANet and Table Transformer. Full Plus-L PDF reading order, enhanced reading order and character-box splitting with `use_word_box=True` remain deferred. Python's Torch, alternative OCR engines and `CustomBaseModel` extensions are not automatically available in the Rust bindings. Consult the SDK guides for supported options and defaults.

The existing [Docker / FastAPI deployment](docker/README.md) uses the original Python implementation; a Rust image has not replaced it. Compare output, time and memory with identical models, parameters and documents. A language change alone does not guarantee a fixed performance multiplier.

## Features

This section describes the original Python implementation. See the SDK guides above for Rust model and parameter support.

- **OCR** uses [RapidOCR](https://github.com/RapidAI/RapidOCR) with PP-OCRv6 Small and ONNX Runtime by default. Other inference engines can be selected explicitly.
- **Layout analysis** defaults to PP-DocLayoutV4. V2, V3 and V4 predict reading order. V3 and V4 support polygonal regions, and V4 also corrects page orientation. Other options include Plus-L, L, M and S. The smaller S model favors speed and can miss regions.
- **Formula recognition** defaults to PP-FormulaNet_plus-M. All three sizes (S, M and L) support ONNX Runtime. S is faster but can struggle with complex formulas. M also supports Torch with separately installed dependencies. Recognition can be limited to display equations.

- PDF table structure recognition defaults to LynxTSR FP32 for rows, columns, and merged cells in ruled and borderless tables. RapidDoc uses PP-OCRv6 Small for cell text, splits cross-column text at gaps, and re-runs OCR on empty cells with visible ink. See the [LynxTSR integration guide](docs/lynxtsr.md).
- Reading-order recovery using layout model output or PP-StructureV3-style XY-cut logic.
- Native Office parsing for Word, PowerPoint, and Excel files.
- Markdown, Word, HTML, JSON, and image output workflows.
- Docker and FastAPI deployment examples.

### Built-in native parsing

RapidDoc reads DOC/DOCX, XLS/XLSX and PPT/PPTX directly without LibreOffice or neural inference. For digital PDFs, the bundled [DocVortex core](rapid_doc/_vendor/docvortex_core/UPSTREAM.md) can recover layout and table structure from the PDF itself.

| `docvortex_mode` | PDF layout behavior |
| --- | --- |
| `off` (default) | Use the configured layout model. |
| `rule` | Try native parsing first on digital pages. |
| `rule_plus_s` | Also use PP-DocLayout-S to locate formulas, equation numbers and seals. |

With a PP-DocLayout model configured, scanned pages and pages where native parsing fails fall back to that model. To inspect native results alone, set `model_type="docvortex_rule"`. Pages without native layout results will be empty.

```python
from rapid_doc import RapidDoc

parser = RapidDoc(
    layout_config={"model_type": "pp_doclayoutv2", "docvortex_mode": "rule"},
    table_config={"rule_table_engine": "docvortex"},
)
results = parser(["document.pdf"], output_dir="output")
```

## Installation

These commands install the original Python implementation, `rapid-doc`, not the Rust engine. For the Rust-backed Python package, see the [Python SDK guide](bindings/python/README.md).

Choose one installation in a fresh Python 3.10–3.14 environment. CPU, CUDA and DirectML distributions all expose the same `onnxruntime` import and should not be installed together.

| Target | Install | Runtime |
| --- | --- | --- |
| CPU | `pip install "rapid-doc[cpu]"` | `onnxruntime` |
| NVIDIA GPU with CUDA | `pip install "rapid-doc[gpu]"` | `onnxruntime-gpu` |
| Cross-platform acceleration | `pip install "rapid-doc[auto]"` | Platform-specific runtime below |

To install from source, replace `auto` with `cpu` or `gpu` if needed.

```bash
git clone https://github.com/RapidAI/RapidDoc.git
cd RapidDoc
pip install -e ".[auto]"
```

## GPU Inference

### Cross-platform acceleration

The installation extra selects dependencies. The device setting controls inference. **The current Python source defaults to `auto`.** With the PyPI release `0.9.13`, set `RAPID_DOC_DEVICE_MODE=auto` explicitly before creating the parser. Rust SDKs, including `rapid-doc-rust`, default to CPU.

| Platform | Runtime installed by `rapid-doc[auto]` |
| --- | --- |
| Windows x64, Python 3.11+ | DirectML with CPU support |
| Linux x64/ARM64, Windows ARM64, Apple Silicon, Python 3.11+ | ONNX Runtime 1.32.0 and WebGPU plugin 0.6.0 |
| Python 3.10 or other platforms | Standard ONNX Runtime where available |

Auto mode checks CUDA, DirectML, WebGPU and CPU in order. It tries the first available candidate and falls back to CPU for a model if GPU initialization fails. Existing CUDA installations can use auto mode without installing `[auto]`. The `[auto]` extra does not install CUDA.

To pin a device, set `RAPID_DOC_DEVICE_MODE` to `cpu`, `cuda:0`, `dml:0`, `webgpu` or `npu:0`. A blank or missing value falls back to `MINERU_DEVICE_MODE`. An explicitly requested GPU raises an error if initialization fails. The `[directml]` and `[webgpu]` extras are also available separately. WebGPU requires Vulkan drivers on Linux and [D3D12 support](https://pypi.org/project/onnxruntime-ep-webgpu/) on Windows.

Acceleration covers ONNX models for OCR, seals, layout, formulas, tables and orientation. Some operators still run on CPU. SLANet uses CPU decoding, as does PP-FormulaNet with DirectML or WebGPU. Caller-provided sessions retain their settings.

### Calibration and diagnostics

In auto mode, DirectML and WebGPU sessions compare their first input against CPU. The GPU must pass the output checks and reduce inference time by more than 10%. Short or close trials use the median of three runs. Calibration increases startup time and memory use. Decisions are cached for 30 days in `~/.cache/rapid_doc/calibration`. If the cache cannot be written, the session keeps its decision in memory. Set `RAPID_DOC_CALIBRATION_DIR` to change the directory or `RAPID_DOC_CALIBRATION=0` to skip calibration. CUDA and explicit devices skip calibration. Inference errors after calibration are not retried.

From the repository root, run `python -m scripts.bench.ocr_ep webgpu` to inspect provider placement, warm inference time and output differences from CPU. Other targets are `cpu`, `dml`, `cuda` and `cuda-ops`. The benchmark uses fixed synthetic inputs and excludes preprocessing, postprocessing and session initialization.

### CUDA

To select a specific CUDA device, set the variable before importing `rapid_doc`:


```python
import os

# Falls back to MINERU_DEVICE_MODE if RAPID_DOC_DEVICE_MODE is unset or blank.
os.environ["RAPID_DOC_DEVICE_MODE"] = "cuda"    # cuda:0
# os.environ["RAPID_DOC_DEVICE_MODE"] = "cuda:1"
```

The GPU extra installs `onnxruntime-gpu` within the project dependency constraint (currently `<=1.23.0`). Match CUDA/cuDNN to the [CUDA Execution Provider requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements). Default OCR and formula inference use ONNX Runtime and do not require switching to Torch.

OCR enables `onnx_ops` by default, and the formula ONNX path also integrates the bundled CUDA operator library. See the [operator library documentation](native/onnx_ops/README.md) for native-library CUDA/cuDNN requirements, build instructions, and platform validation coverage. The operator library is separate from `onnxruntime-gpu`; installing the runtime alone does not establish that the native library and its system dependencies are ready.

The portable `py3-none-any` wheel omits custom CUDA operators. Standard CUDA OCR sessions can still run with a compatible runtime. Explicitly requesting the operators requires a compatible native library.

### Optional PaddleOCR-VL integration

[Deploy a PaddleOCR-VL server](https://www.paddleocr.ai/main/version3.x/pipeline_usage/PaddleOCR-VL.html#31-vlm) and match its version and endpoint below. Supported version settings are `v1`, `v1.5`, `v1.6` and `v1.8`.

```python
import os

os.environ["PADDLEOCRVL_VERSION"] = "v1.8"
os.environ["PADDLEOCRVL_VL_REC_BACKEND"] = "vllm-server"
os.environ["PADDLEOCRVL_VL_VL_REC_SERVER_URL"] = "http://localhost:8118/v1"

from rapid_doc import RapidDoc
from rapid_doc.model.layout.rapid_layout_self import ModelType as LayoutModelType
from rapid_doc.model.custom.paddleocr_vl.paddleocr_vl import (
    PaddleOCRVLFormulaModel, PaddleOCRVLOCRModel, PaddleOCRVLTableModel,
)

parser = RapidDoc(
    layout_config={"model_type": LayoutModelType.PP_DOCLAYOUTV3},
    ocr_config={"custom_model": PaddleOCRVLOCRModel()},
    formula_config={"custom_model": PaddleOCRVLFormulaModel()},
    table_config={"custom_model": PaddleOCRVLTableModel()},
)
```

## Quick Start

Run this example from the repository root or replace the sample paths with your own files.

```python
from pathlib import Path

from rapid_doc import RapidDoc

root = Path.cwd()
output_dir = root / "output"

doc_path_list = [
    root / "demo/pdfs/示例1-论文模板.pdf",
    root / "demo/docx/test.docx",
]

engine = RapidDoc()
outputs = engine(doc_path_list, output_dir=output_dir)

for output in outputs:
    print(output.markdown)
```

## Docker

RapidDoc provides Docker deployment examples for quickly setting up CPU/GPU environments.

- [Docker guide](docker/README.md)
- [FastAPI guide](docker/README_API.md)
- [Docker Hub image](https://hub.docker.com/r/hzkitty/rapid-doc)

## Online Demo

Try the Gradio demo on ModelScope:

[RapidDoc on ModelScope](https://www.modelscope.cn/studios/RapidAI/RapidDoc)

## Examples and Parameters

- [Code example](demo/demo.py)
- [Parameter guide](docs/analyze_param.md)
- [FastAPI example](docker/README_API.md)

## Model Downloads

If model paths are not specified, RapidDoc downloads models automatically on first run.

- [RapidDoc models: layout, formula, table](https://www.modelscope.cn/models/RapidAI/RapidDoc)
- [RapidOCR models](https://www.modelscope.cn/models/RapidAI/RapidOCR)
- [RapidTable models](https://www.modelscope.cn/models/RapidAI/RapidTable)

## Benchmark

See the [RapidDoc comparison with AnyDoc and pdf-inspector](docs/benchmarks/firecrawl.md) for same-machine results on the public Office fixtures and 200 OpenDataLoader Bench PDFs.

### OmniDocBench v1.6_full

RapidDoc scored **93.406** in our evaluation across 1,651 pages using PP-DocLayoutV4, PP-OCRv6 Small, PP-FormulaNet_plus-M and LynxTSR. Higher is better for ↑ columns and lower is better for ↓ columns.

| Model Type | Methods | Size | Overall↑ | Text<sup>Edit</sup>↓ | Formula<sup>CDM</sup>↑ | Table<sup>TEDS</sup>↑ | Table<sup>TEDS-S</sup>↑ | Read Order<sup>Edit</sup>↓ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MinerU2.5-Pro | Specialized VLMs | 1.2B | **95.75** | <ins>0.036<ins> | **97.45** | **93.42** | **95.92** | <ins>0.120<ins> |
| GLM-OCR | Specialized VLMs | 0.9B | <ins>95.22<ins> | 0.044 | <ins>97.18<ins> | <ins>92.83<ins> | <ins>95.39<ins> | 0.133 |
| PaddleOCR-VL-1.5 | Specialized VLMs | 0.9B | 94.93 | 0.038 | 96.89 | 91.67 | 94.37 | 0.130 |
| PaddleOCR-VL | Specialized VLMs | 0.9B | 94.18 | 0.040 | 95.91 | 90.65 | 93.74 | 0.135 |
| Youtu-Parsing | Specialized VLMs | 2.5B | 93.74 | 0.044 | 93.63 | 92.02 | 95.00 | **0.116** |
| Qianfan-OCR | Specialized VLMs | 4B | 93.90 | 0.04 | 95.08 | 90.53 | 93.31 | 0.13 |
| Ovis2.6-30B-A3B | General VLMs | 30B | 93.70 | **0.035** | 95.17 | 89.44 | 92.40 | 0.135 |
| **RapidDoc** | Pipeline Tools | - | **93.406** | **0.046** | **94.865** | **89.952** | **95.027** | **0.127** |
| Logics-Parsing-v2 | Specialized VLMs | 4B | 93.33 | 0.041 | 95.65 | 88.42 | 91.98 | 0.137 |
| ABot-OCR | Specialized VLMs | 2B | 93.30 | 0.037 | 94.86 | 88.69 | 91.87 | 0.137 |
| FireRed-OCR | Specialized VLMs | 2B | 93.26 | 0.037 | 95.44 | 88.04 | 91.06 | 0.131 |
| **RapidDoc (V3)** | Pipeline Tools | - | **93.082** | **0.046** | **94.812** | **89.034** | **94.109** | **0.134** |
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
