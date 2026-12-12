# 原生 PDF 与 Office 评测

2026-12-12 本地基线。RapidDoc 使用基于 `3ca91c0` 的工作区，包含未提交优化。对照仓库 docling.rs 为 `ca15ef0c`。测试环境为 Windows、Intel Core Ultra 9 185H、Python 3.12.10。模型流水线的评测见 [OmniDocBench](../omnidocbench/README.md)。

## PDF

[OpenDataLoader Bench](https://github.com/opendataloader-project/opendataloader-bench) 共 200 份 PDF。以下为评测器输出均值换算的百分制分数。[完整指标与原始批次耗时](results/pdf.csv)

| 引擎 | 综合 | NID | TEDS | TEDS-S | MHS |
| --- | ---: | ---: | ---: | ---: | ---: |
| RapidDoc Rust | 90.43 | 91.35 | 92.00 | 93.41 | 87.43 |
| docling.rs | 60.34 | 90.70 | 0.00 | 0.00 | 0.00 |

RapidDoc 使用 `txt`、`docvortex_rule` 规则版面，开启表格、关闭公式模型。docling.rs 使用 `text_layer_only=True`、`do_ocr=False`。两者输出范围不同，耗时和结构分仅代表上述配置。没有同口径的 Python PDF 结果。

表中沿用 `rapid-pdf` 原始评分，后续 Rust 优化批次 `rapid-pdf-borrow` 的 200 份 Markdown 与评分输入逐字节一致。另一次双进程交替计时中，优化前后总耗时为 138.672 秒和 136.080 秒，减少 1.87%。该配对实验独立于 CSV 的单次计时。

## Office

docling.rs 的 74 份样本中，67 份有 Markdown 参考答案。下表列出现代格式，旧格式和各引擎耗时见对应 CSV。每格按 **词级 F1 / 表格单元格召回率 / 标题召回率** 排列，单位为 %。

| 格式 | 文件数 | RapidDoc Rust | RapidDoc Python | docling.rs |
| --- | ---: | ---: | ---: | ---: |
| [DOCX](results/docx.csv) | 40 | 98.0 / 95.8 / 98.5 | 98.0 / 95.8 / 98.5 | 98.8 / 99.4 / 100.0 |
| [PPTX](results/pptx.csv) | 8 | 94.2 / 90.5 / 100.0 | 94.2 / 90.5 / 100.0 | 96.1 / 100.0 / 100.0 |
| [XLSX、XLSM](results/xlsx.csv) | 17 | 91.3 / 80.0 / 38.1 | 91.3 / 80.0 / 38.1 | 93.3 / 100.0 / 0.0 |

使用 docling.rs 的 `scripts/conformance/mineru_compare.py` 对 `tests/data/<格式>/sources` 中有参考答案的文件逐份评分，再按指标取平均。参考答案没有表格或标题时跳过对应召回率。单元格召回率衡量内容覆盖，无法验证行列位置和合并结构。表中双端指标相同不代表输出完全相同。

跨表图表、独立图表页和批注优化前，同一批 17 份 Excel 的双端结果为 83.7 / 73.6 / 31.0。Rust 交替运行 16 轮，整批耗时中位数从 138.73 ms 变为 140.00 ms。

### AnyDoc 兼容性

使用 [Office 检查清单](../../docs/benchmarks/firecrawl-office-checks.tsv) 中的文件哈希和文本或正则条件。每项检查计一次，未生成内容的文件仍计入分母。

| 引擎 | 非空输出 | 检查通过数 | 通过率 |
| --- | ---: | ---: | ---: |
| RapidDoc Rust | 28 / 28 | 145 / 178 | 81.46% |
| RapidDoc Python | 28 / 28 | 144 / 178 | 80.90% |
| docling.rs | 22 / 28 | 111 / 178 | 62.36% |

## 记录口径

- CSV 中评分为 0 到 1 的小数，空值表示未测或不适用。各批次按文件名和 SHA-256 核对输入。`run` 对应本地 `build/docling-native/prediction/` 下的批次目录。
- 从内存中的文件字节计时到生成 Markdown，首个文件预热一次。PDF 每份运行一次，Office 每份运行五次取中位数，`total_ms` 为该组文件耗时之和。若有文件缺少计时则留空。各批次独立运行，耗时只作参考。
- 本轮没有与各格式及批次一一对应的峰值内存采样，`peak_rss_mib` 留空。后续对比应沿用相同输入、解析配置和评分脚本，并区分整批与单格式的内存峰值。
