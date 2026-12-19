# LynxTSR 表格识别

原 Python `rapid_doc` 和 Rust SDK（含 `rapid_doc_rust`）默认使用 LynxTSR FP32 识别 PDF 表格结构。

```python
from rapid_doc import RapidDoc

engine = RapidDoc(table_config={
    "model_type": "lynxtsr",
    "use_rule_table": False,
})
result = engine("input.pdf")
```

也可以在现有表格模型配置中加入 `"fallback_model_type": "lynxtsr"`，由现有回退选择器决定何时采用候选。
指定 `model_dir_or_path` 或 `fallback_model_dir_or_path` 时，传入包含以下两个文件的目录。
两套引擎都从魔塔 `RapidAI/RapidDoc` 的 `table/lynxtsr/` 自动下载并核对 SHA-256。
Python、Rust SDK 和 Docker 默认把两个文件直接放在 `RAPID_MODELS_DIR` 根目录，与版面和公式模型同级。已有的 `eyes_splitter.onnx` 和 `head.onnx` 可保留在根目录或旧的 `lynxtsr/` 子目录，校验通过后直接复用。

| 文件 | SHA-256 |
| --- | --- |
| `lynxtsr_eyes_splitter.onnx` | `49fce9ac7aed286352c6590e5e3fd954039b309ada764f92d6a0c49566402198` |
| `lynxtsr_head.onnx` | `f1e88cd6255c7083ce0a49fbd0210949686a0be921984e21e5507d9b114103bb` |

CPU 和 CUDA 共用这两个模型。两个 ORT 会话都在同一 CUDA 设备时，合并头通过 I/O Binding 读取 splitter 的显存特征。

原生 Python 和 Rust 的 LynxTSR 路径都会利用单元格边界拆分有空白间隔的跨列文字，并对有字迹的空单元格补识别。
默认复用 RapidDoc 的 PP-OCRv6 Det Small 和 Small Rec。通过 `table_config["lynxtsr_ocr_refine"] = False`
可关闭两项处理，供精度和耗时对照。

原 Python 的 CUDA 环境可用 `table_config["engine_cfg"]["lynxtsr_cuda_graph"] = True` 尝试捕获单表 splitter。
捕获失败会记录原因并回到普通执行。GPU 部署需在目标机器上核对算子分配、输出一致性和延迟。

上游版本为 `torvexlabs/lynxtsr@6f18fee3ba4dd3384eae5caeb0c31f8df8bd1c18`，权重 revision 为
`9a985514171f39415ec3fbc7f21082254da95d97`。模型和移植代码沿用 Apache-2.0。
[上游代码](https://github.com/torvexlabs/lynxtsr) · [权重版本](https://huggingface.co/Torvexlabs/lynxtsr/tree/9a985514171f39415ec3fbc7f21082254da95d97)
