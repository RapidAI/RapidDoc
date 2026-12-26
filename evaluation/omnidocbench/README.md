# OmniDocBench 评测

从仓库根目录启动脚本。

| 脚本 | 用途 |
| --- | --- |
| `RapidDoc_end2end.py` | 用原生 Python 生成预测 |
| `RapidDoc_rust_end2end.py` | 用 Rust Python 绑定生成预测 |
| `RapidDoc_table_ab_eval.py` | 在固定 PDF 子集上比较表格配置 |
| `omnidocbench-eval.ps1` | 从 PowerShell 调用 Docker，为已有 Markdown 预测评分 |
| `omnidocbench-eval.sh` | 从 Linux 调用 Docker，为已有 Markdown 预测评分 |
| `generate_result_tables.py` | 从评分 JSON 汇总指标并生成 CSV |
| `review/review_eval.py` | 查看并对比历史评测结果 |

运行全量预测前，在对应脚本内设置输入、输出目录和模型配置。评分和汇总可以直接传入路径。

Rust 评测脚本按照文件名排序，单线程预读最多 4 个 PDF，排队文件合计不超过 192 MiB。超限文件按路径同步读取。脚本会跳过已有 Markdown 的页面，每次比较不同版本请使用空的独立输出目录。记录解析总耗时时，后台读取与推理重叠，只计入实际等待。设置 `RAPIDDOC_PROFILE=1` 可查看分阶段计时，嵌套阶段不能重复累加。

2026-12-18 在 RTX 4090 上抽测同一批 150 页 PDF。Rust + CUDA 使用 RapidFormula-M 和原生 CUDA 解码插件，耗时从 133.38 秒降到 124.54 秒。逐页比较 Markdown、导出图片和两类 JSON，150 页全部一致。该抽测保留 OCR 识别批次、检测单区域输入和原有补白方式。150 页抽测只用于优化前后对比，不折算全量耗时。

```powershell
.\evaluation\omnidocbench\omnidocbench-eval.ps1 -GroundTruth 'E:\Download\OmniDocBench\OmniDocBench.json' -Predictions 'E:\Download\OmniDocBench\full_omni_v4_rapid' -Results 'E:\Download\OmniDocBench\result_full_omni_v4_rapid'
python evaluation/omnidocbench/generate_result_tables.py 'E:\Download\OmniDocBench\result_full_omni_v4_rapid' evaluation/omnidocbench/results/overall_full_omni_v4_rapid.csv
```

Linux 服务器上可以直接对已有预测评分，容器上限为 6 核 CPU 和 12 GiB 内存。

```bash
bash evaluation/omnidocbench/omnidocbench-eval.sh /data/OmniDocBench.json /data/predictions /data/result
```

两个脚本共用同目录的 `docker_score.py`，单独复制脚本时请同时复制该文件。默认在 Linux 容器中使用 `forkserver` 预加载 LaTeX 和表格评分模块，保留超时保护。页面匹配、CDM、TEDS 分别使用 4、6、4 个工作线程或进程。若需对照，PowerShell 追加 `-StartMethod spawn -MatchWorkers 4`，Bash 在结果目录后追加 `spawn 4`，建议使用独立结果目录。

已有的指标汇总 CSV 和新生成的汇总都放在 `results/`。原始 PDF、预测 Markdown、图片、评分明细 JSON 和日志放在外部评测数据目录。核对工具沿用 `pdfs`、`<预测目录名>` 和 `result_<预测目录名>` 的目录约定，详见[评测核对页面](../../docs/evaluation-review.md)。

## V4 + LynxTSR 全量评测

[P2.4.7 Python 逐文件调度全量复测](performance_p247.md) · [P2.4.3 Python 共享模型多批次评测](performance_p243.md) · [P2.3 六轮串行速度评测和任务状态](performance_p23.md)

另见 [Python 设备对照](python_providers.md)，包含核显上的 665 个表格裁图和 CUDA 变尺寸回归。
另见 [Rust 设备对照](rust_providers.md)，包含核显上的整页解析和公式批量测试。
模型体积、无损压缩和半精度权重对照见[默认模型抽查](model_storage.md)。

OmniDocBench v1.6 全量 1,651 页，各组均在同一张 RTX 4090 上完成解析，失败 0 页。耗时不含评分。综合分按原始精度计算，取文字得分（1 减页均编辑距离后乘 100）、公式 CDM 和表格 TEDS 的平均值，展示时保留三位小数。

12 月 26 日的两次全量评测分别独占同一张 RTX 4090，使用当时的默认配置。评测完成后又调整了 RapidFormula-PDF 的回退规则，调整后的版本尚未重跑全量评测。

12 月 19 日晚的全量复测采用官方 Notebook 口径。Python 逐文件输入，Rust 通过 Python 绑定每批输入 16 份文档，最多同时解析 2 份。Python 在 23:13:08 至 23:49:50 运行，Rust 默认权重全量测试在 23:29:50 至 23:48:06 运行，两者共享同一张 RTX 4090。耗时包含读取、解析、写出 Markdown 和结果哈希校验，不能据此判断独占 GPU 时的性能变化。Rust 六项原始分数与当天早先的记录完全相同，沿用同一份 CSV。

12 月 19 日早先的 Rust 评测使用 `710228b`、ORT GPU 1.23.0、PP-DocLayoutV4（OmniDocAI 权重）和 RapidFormula-M 默认 8 路 CUDA 解码。复现时需在 Rust 评测脚本中指定对应的版面权重，设置 `layout_config.docvortex_mode="off"`、`table_config.use_rule_table=False` 和 `table_config.lynxtsr_ocr_refine=True`。这组结果不覆盖原生规则表格路径。Docker 评分另耗时约 16 分 18 秒，页面匹配、CDM 和 TEDS 均无超时。

| 后端 | 总分 ↑ | 文字编辑距离 ↓ | 公式 CDM ↑ | 表格 TEDS ↑ | TEDS-S ↑ | 阅读顺序编辑距离 ↓ | CUDA 解析耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Rust（2026-12-26 默认配置，独占 GPU）](results/overall_full_v4_lynxtsr_rust_rapidformula_20261226.csv) | **93.510** | 0.046 | 95.053 | 90.047 | 95.027 | 0.126 | **1,038.80 s** |
| [Python 原生（2026-12-26 默认配置，独占 GPU）](results/overall_full_v4_lynxtsr_python_rapidformula_20261226.csv) | **93.469** | 0.046 | 95.053 | 89.940 | 95.027 | 0.126 | **1,278.26 s** |
| [Rust（2026-12-19 晚，共享 GPU）](results/overall_full_v4_lynxtsr_rust_rapidformula_20261219.csv) | **93.509** | 0.046 | 95.051 | 90.047 | 95.027 | 0.126 | 1,095.93 s |
| [Python 原生（2026-12-19 晚，共享 GPU）](results/overall_full_v4_lynxtsr_python_rapidformula_20261219.csv) | **93.468** | 0.046 | 95.051 | 89.940 | 95.027 | 0.126 | 2,202.47 s |
| [Rust（RapidFormula-M，2026-12-19）](results/overall_full_v4_lynxtsr_rust_rapidformula_20261219.csv) | **93.509** | 0.046 | 95.051 | 90.047 | 95.027 | 0.126 | 1,304.78 s |
| [Rust（RapidFormula-M，2026-12-18）](results/overall_full_v4_lynxtsr_rust_rapidformula_20261218.csv) | **93.509** | 0.046 | 95.051 | 90.048 | 95.027 | 0.126 | 1,353.97 s |
| [Python 原生（RapidFormula-M，2026-12-18）](results/overall_full_v4_lynxtsr_python_rapidformula_20261218.csv) | **93.379** | 0.046 | 94.816 | 89.940 | 95.027 | 0.126 | 1,724.30 s |
| Rust（RapidFormula-M，早期原生 CUDA 解码插件） | **93.475** | 0.046 | 95.051 | 89.948 | 95.027 | 0.126 | 1,849.0 s |
| [Rust（原版 Plus-M，三档表格旋转）](results/overall_full_v4_lynxtsr_rust_default_20261216.csv) | **93.406** | 0.046 | 94.865 | 89.952 | 95.027 | 0.127 | 2,712.6 s |
| [Rust（2c8ae0a）](results/overall_full_v4_lynxtsr_rust_2c8ae0a_20261213.csv) | **93.362** | 0.046 | 94.865 | 89.820 | 94.995 | 0.127 | 2,645.8 s |
| [Python（2c8ae0a，auto 选中 CUDA）](results/overall_full_v4_lynxtsr_python_2c8ae0a_20261213.csv) | **93.355** | 0.046 | 94.852 | 89.812 | 94.995 | 0.127 | 3,013.6 s |
| [Rust（V4 版面规则）](results/overall_full_v4_lynxtsr_rust_layout_policy_20261212.csv) | **93.362** | 0.046 | 94.865 | 89.820 | 94.995 | 0.127 | 2,636.6 s |
| [Rust（像素裁图）](results/overall_full_v4_lynxtsr_rust_20261212.csv) | **93.362** | 0.046 | 94.865 | 89.820 | 94.995 | 0.127 | 2,656.2 s |
| [Rust](results/overall_full_v4_lynxtsr_rust_20261211.csv) | **93.350** | 0.046 | 94.865 | 89.784 | 94.867 | 0.127 | 2,659.4 s |
| [Python（auto 选中 CUDA）](results/overall_full_v4_lynxtsr_auto_cuda_20261213.csv) | **93.355** | 0.046 | 94.852 | 89.812 | 94.995 | 0.127 | 3,072.8 s |
| [Python](results/overall_full_v4_lynxtsr_python_20261211.csv) | **93.341** | 0.046 | 94.852 | 89.770 | 94.867 | 0.127 | 3,101.3 s |

Python 的 CUDA 评测使用 ORT GPU 1.23.0，启用 LynxTSR CUDA I/O 绑定，每张表重新绑定动态输出。1,651 份 Markdown 中有一份为空，该页仅标注页眉。各轮之间还有表格后处理、预处理和文件写出方式的变化。

2026-12-16 使用 Rust CUDA 在 RTX 4090 上重新解析并评分全部 1,651 页，解析失败 0 页。默认配置使用 OmniDocAI 的 PP-DocLayoutV4 权重、LynxTSR、PP-OCRv6 Small（检测和识别）及 PP-FormulaNet Plus-M，关闭表格回退。

### Rust 表格旋转规则对照

2026-12-14。从 OmniDocBench v1.6 选取标注有表或 `2c8ae0a` 输出有表的 480 页，沿用 RTX 4090 和 V4 + LynxTSR，关闭表格回退。评分覆盖 458 页的 665 张标注表格。

| 旋转规则 | TEDS ↑ | TEDS-S ↑ |
| --- | ---: | ---: |
| `2c8ae0a` | 89.820 | 94.995 |
| 四档 | **89.952** | **95.027** |
| 三档 | **89.952** | **95.027** |

三档和四档的 480 份 Markdown 逐字节一致。相对基线仅一页的表格变动，单表 TEDS 从 12.047 升至 72.254。三档将竖框条件统一为至少 8 个且占比至少三分之二，低置信度候选通过 OCR 复核后才旋转。

随后用三档规则重跑全部 1,651 页，各项汇总指标与此前的对照结果一致。 [全量评分](results/overall_full_v4_lynxtsr_rust_default_20261216.csv)

### 自适应 DPI 子集对照

在 1,651 页中筛出开启自适应 DPI 后计算值高于 200 的 41 页。计算差值均小于 0.00002 DPI，页尺寸向上取整后有 27 页至少一边多出 1 像素。使用同一 Rust CUDA 构建和 V4 + LynxTSR 评测两组，均关闭表格回退。

| 自适应 DPI | 总分 ↑ | 文字编辑距离 ↓ | 公式 CDM ↑ | 表格 TEDS ↑ | TEDS-S ↑ | 阅读顺序编辑距离 ↓ | CUDA 解析耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 关闭 | **97.659** | 0.01377 | 97.281 | 97.073 | 98.616 | 0.267 | 42.1 s |
| 开启 | 97.512 | 0.01404 | 96.769 | 97.170 | 98.659 | 0.267 | 41.7 s |

两组均成功解析 41 页。Python 和 Rust 保留默认关闭。

V4 默认沿用常规重叠过滤及原有图表归组。基于独立子表间距的外框过滤和图表标注重分配继续用于其他版面模型。这两条规则在 V4 全量中分别造成整表误拆，以及部分文字段落边界和顺序变化。

## V4 权重全量对照

OmniDocBench v1.6 全量 1,651 页使用同一份 Rust CUDA 构建、LynxTSR、OCR、公式和后处理，只更换 V4 版面权重。方向校正和 DocVortex 均关闭。

| 版面权重 | 总分 ↑ | 文字编辑距离 ↓ | 公式 CDM ↑ | 表格 TEDS ↑ | TEDS-S ↑ | 阅读顺序编辑距离 ↓ | CUDA 解析耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OmniDocAI V4 | **93.348** | **0.04593** | **94.859** | 89.784 | 94.867 | **0.127** | 2,664.6 s |
| PaddlePaddle 官方 V4 | 93.022 | 0.04848 | 93.624 | **90.241** | **95.326** | 0.128 | **2,595.7 s** |

当前默认采用 OmniDocAI V4。《华尔街日报》2025-01-08 第 18 页有 6 张标注表，官方 V4 输出 5 张，OmniDocAI V4 输出 0 张。此前用 UNET_SLANET_PLUS 的全量评分可供历史参考。[官方版历史评分](results/overall_rust_layout_ab_8e3b205_v4.csv) · [OmniDocAI 版历史评分](results/overall_rust_layout_ab_8e3b205_omnidoc_v4.csv)

使用同一份 OmniDocAI Paddle 权重重新导出 FP32 ONNX（opset 17）。28 页在 ONNX Runtime CPU 上输入相同张量，六个输出逐元素一致。另用 68 页筛查版面框，在 IoU 0.50 的匹配口径下，表格阈值从 0.30 降至 0.20 未增加匹配数。44 页的前后处理实验中，更换缩放插值未带来各类别一致提升，放宽跨类别包含过滤在一页找回两个公式框，但若同时放宽表格过滤，会在另一页多输出一个未匹配框。

进一步用 Python CPU 端到端核对上述两页，仅放宽独立公式的跨类别包含过滤。两页输出的 Markdown 逐字节一致，OmniDocBench 的文字、公式、表格和阅读顺序评分均相同。

《华尔街日报》这页的三个匹配表格候选，均在跨类别 NMS 中输给了位置相同、置信度更高的 `content` 框。在同一批 44 页上，给表格候选的 NMS 排序分数加 0.05 或 0.10 均无变化。加 0.20 时，这页的匹配表格从 0 张增到 1 张，其余 43 页的表格、公式和文字框匹配数不变。用 Python CPU 重跑该页，表格 TEDS 从 0 增到 9.347，文字编辑距离从 0.02685 降至 0.02373，阅读顺序分数相同。这个改动仍为实验，整页收益仅在该页得到验证。

## LynxTSR 表格回归样例

用 Python CPU 重跑 RapidDoc 并保存传给 LynxTSR 的实际裁图，再用上游 LynxTSR + LynxOCR 复跑同一 PNG。Space 和 RapidDoc 所用 FP32 结构权重的 SHA-256 一致。下表为单表 TEDS / TEDS-S，标注裁图来自 OmniDocBench。

| PDF | RapidDoc | 上游同裁图 | 复查结果 |
| --- | --- | --- | --- |
| `book_zh_GB14536.11998_extracted_page_145.pdf` | V3/V4 52.778 / 58.333 | 51.528 / 58.333 | 两者在 RapidDoc 裁图上都预测 5×3，末行仅中列有空格，左右单元格跨两行。Space 截图是 4×3，仍把最后三行时间合在一格。上游用标注裁图恢复 6×3，得 91.458 / 100。 |
| `book_zh_GB115041989_extracted_page_9.pdf` | V3 97.192 / 100，V4 88.342 / 91.429 | V4 裁图 88.775 / 91.429 | 上游在 V4 裁图也多出左列。左侧少取 5% 后恢复 4×7，得 97.098 / 100。关闭补识别只会清空 RapidDoc 多余列里的横线和 `i`，列仍在。 |
| `jiaocaineedrop_jiaocai_needrop_en_397.pdf` | V4 40.003 / 52.500 | 45.101 / 52.500 | 同裁图的两版都是 9×2，也都合并了 Time 和 Fee。RapidDoc 补识别把两个空格填成 `1`、`0`，关闭后为 45.003 / 52.500。上游标注裁图为 66.774 / 85，仍有合并关系错误。 |

四周补白和提高空格补识别的单字符阈值先作为实验保留。英语试卷的同裁图结构 TEDS-S 随白边宽度在 52.500 到 90.000 之间波动，当前三页的结果不足以决定默认启用。后续用上游、现有 RapidDoc 和候选策略在同一批裁图上对照，记录逐表退化和额外耗时。

已有 40 张同裁图复测的结构 TEDS-S 均值相同，都是 93.912。端到端表格 TEDS 均值为 LynxTSR + LynxOCR 88.269、RapidDoc Python 88.645、RapidDoc Rust 88.430。Python 逐表为 14 胜、17 平、9 负，Rust 为 10 胜、21 平、9 负。典型失分包括索引数字串入邻字、`4n+2` 被插入空格、破折号识别成汉字“一”。复评时同时记录均值和逐表输赢。
