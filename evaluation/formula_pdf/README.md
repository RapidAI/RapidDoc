# 电子版 PDF 公式评测

在项目根目录运行。准备含 arxiv 和 zh_journal 两个子目录的本地 PDF 库。使用项目推理环境、模型及 Pillow 10.1 或以上版本。缓存含原文页面和 pickle 对象，仅在受信任的本机目录保存及加载。

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export RAPID_DOC_DEVICE_MODE=cuda
SRC=/path/to/pdf-library
E=evaluation/formula_pdf
python "$E/collect.py" "$SRC" fresh
python "$E/bench.py" fresh hybrid hybrid.jsonl
python "$E/bench.py" fresh visual vision.jsonl
python "$E/bench.py" fresh pdf glyph.jsonl
python "$E/sample.py" fresh sheets
python "$E/pipeline.py" "$SRC" fresh hybrid pages-hybrid.jsonl
python "$E/pipeline.py" "$SRC" fresh visual pages-vision.jsonl
RAPID_DOC_DEVICE_MODE=cpu python "$E/bench.py" fresh hybrid cpu.jsonl --per-source 4
```

- 输出目录和结果文件须使用新名称。collect 在独立进程中截取版面识别后的公式框，将原始 PDF 第 2、3 页一起处理。可通过 `--exclude previous.json` 排除已有清单的文件名。默认每类抽 36 份，通过文本层检查后保存，实际数量见 manifest.json。
- bench 对同一批框计时，跳过空文档。按文档累计 elapsed 秒，predictions 顺序对应缓存，每项为 LaTeX、是否由 PDF 模型处理、路由原因。visual 仅运行 RapidFormula-M。pdf 未命中时留空，不计后续文本或图片补救。hybrid 计入视觉回退。公式阶段不含模型加载、版面、OCR、后续重试与导出。
- pipeline 对两类来源分别用另一份含公式的文档预热，然后各测试前 6 份。记录 doc_analyze 渲染、版面、公式及 OCR 耗时。关闭表格及流水线并行，不含读盘、预切页和导出。
- sample 按来源、类别分层随机抽取行内 48 和行间 16 个框，编号从 0 开始。用 sample.json 中的 key、index 索引对应结果，结合原页检查。忽略字体、空格、两端标点和等价写法，计入影响含义的装饰符。各组共同剔除非公式及不完整框。该抽查无法衡量版面漏检或全量 CDM。

## 行内、行间均优先 PDF 的复测

使用同一份 blind 缓存和模型。上一版是仅行内优先 PDF 的版本，评测前保存在隔离目录的 inline_prev/rapid_doc。以下性能均来自 Python。GPU 公式耗时取两轮平均，CPU 和页面分析各一轮。CPU 原子集取全量日志中两个来源各前 4 份，450 框。

| 指标 | 上一版 | 行内及行间均优先 PDF |
| --- | ---: | ---: |
| CPU 公式 · 2697 框 | 205.78 s | 145.91 s |
| CPU 公式 · 450 框 | 14.77 s | 13.55 s |
| GPU 公式 · 2697 框 | 27.74 s | 27.74 s |
| GPU 页面分析 · 24 页 | 10.55 s | 10.08 s |
| 行内 PDF 接管 | 2283/2389 | 2171/2389 |
| 行间 PDF 接管 | 0/308 | 230/308 |
| 视觉模型处理 | 414 | 296 |
| 原样本回归 | 107/110 | 110/110 |
| 追加样本复核 | 55/58 | 56/58 |

GPU 两次新版输出完全一致。CPU 和 GPU 的路由一致，有一处 LaTeX 文本分组不同。新版 CPU 全量耗时减少 29.1%。子集仅减少 8.3%，其中视觉处理量从 34 增至 37 框。总体耗时也取决于回退公式的长度和批次分布。

在服务器的隔离目录执行以下命令可重新比较。输出文件名需未使用过。每次在新进程加载指定源码。两版都使用相同的 batch 配置。

```bash
E=evaluation/formula_pdf
for device in cpu cuda; do
  RAPID_DOC_DEVICE_MODE=$device PYTHONPATH="$PWD/inline_prev:$PWD:${PYTHONPATH:-}" python "$E/bench.py" blind hybrid "before-$device.jsonl"
  RAPID_DOC_DEVICE_MODE=$device PYTHONPATH="$PWD:${PYTHONPATH:-}" python "$E/bench.py" blind hybrid "after-$device.jsonl"
done
python "$E/sample.py" blind regression
python "$E/sample.py" blind development --seed 228172 --inline 16 --display 32 --exclude regression/sample.json
python "$E/sample.py" blind check --seed 228173 --inline 16 --display 16 --exclude regression/sample.json development/sample.json
```

原样本和 96 个开发框均参与排错。定版后从相同文档另抽 64 框，与前两组不重叠。按样本内零起编号排除截断或非公式的 3、14、32、33、37、38。两版均把第 7 项化学式的下标写到基线，第 62 项视觉结果的矩阵多出一列空白。上一版第 51 项重复嵌套下标，新版修复。行内均为 25/26，行间从 30/32 变为 31/32。未用独立标注集验证总体精度。

## 2026-12-26 之前的基线测试

复用同一份 blind 缓存，或用 exclude.json 排除前三批开发集。旧版对照运行同一个 hybrid 命令，将旧版源码目录放在 PYTHONPATH 最前。两版使用相同的 ONNX 权重。服务器仅运行 Python，Rust 和 Chrome WASM 做本地回归。

| 方案 | 抽查行内 | 抽查行间 | RTX 4090 公式 2697 框 | i7-13700KF 公式 450 框 | GPU 页面分析 24 页 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 纯视觉 M | 72/79 | 31/31 | 50.03 s | 115.24 s | 14.01 s |
| 旧混合 | 75/79 | 29/31 | 23.91 s | 6.88 s | 8.44 s |
| 新混合 | 76/79 | 31/31 | 27.43 s | 15.18 s | 9.03 s |

GPU 公式批次 8，CPU 批次 1。GPU 新版第二次用时 27.64 秒，全部预测相同，其余耗时为单轮。72 份文档 144 页中有 62 份检出公式。新版 PDF 处理 2283 框，其余 106 个行内框和 308 个行间框由视觉处理。纯 PDF 单独运行 15.96 秒，有 168 个框未产出 LaTeX。

本次抽查的 128 框中排除编号 5、9、14、23、26、32、42、43、46、67、83、90、93、100、102、105、110、122。纯视觉错误 3、6、10、15、17、21、31，旧混合错误 2、17、31、60、106、125，新混合错误 17、31、106。样本未经独立标注，组间差异小，不宜推断整体精度变化。

## 2026-12-26 行内、行间均优先 PDF 的风控修复复测

沿用上面 72 份电子 PDF 的 blind 缓存。两版均为行内、行间优先 PDF，风险框交给 M。修复前使用隔离目录 prev_risk 下的代码（rapid_formula_pdf.py 的 SHA-256 前缀 86e49430），修复后为 20446dfd。两版统一模型、预热和批次。对应结果文件为 risk-before-{cpu,gpu,gpu2,pure}.jsonl、risk-pages-before.jsonl 和 release-{cpu,gpu,gpu2,pure,pages}.jsonl。

| 指标 | 修复前 | 修复后 |
| --- | ---: | ---: |
| 行内 / 行间视觉回退 | 218 / 78 | 121 / 79 |
| i7-13700KF 公式 2,697 框 | 145.80 s | 119.29 s |
| 同轮 CPU 450 框子集 | 13.72 s | 7.59 s |
| RTX 4090 公式 2,697 框，两轮 | 27.86 / 27.52 s | 25.09 / 26.34 s |
| GPU 页面分析 24 页 | 10.16 s | 9.67 s |
| 纯 PDF 未输出 / 2,697 | 287 | 149 |

CPU、页面分析及纯 PDF 各测一轮。CPU 450 框取两来源各前 4 份，其中视觉回退从 37 降至 14。公式单独计时包含字形提取及回退，不含初始化、文件读取、版面检测和最终导出。页面分析包含渲染、版面、公式和 OCR，关闭表格和并行，两版 506 框均有输出。两次 GPU 输出完全一致。CPU 与 GPU 路由一致，1 框的数字与短横线分组不同。

回归和追加抽样共 192 框，排除 24 个非公式或残缺框。混合模式 168 个可评分框逐字相同，沿用此前人工评分，分别为 110/110 和 56/58。纯 PDF 将未输出计为失败时，正确数从 147 增至 150，新增输出 4 框，其中 1 框误把逗号识成右括号。样本曾用于开发，不能推断全量精度。混合模式中 92 框 LaTeX 发生变化，均在该评分集外。另对照原图检查变化框，包含重音、条件概率和否定集合关系等例子。
