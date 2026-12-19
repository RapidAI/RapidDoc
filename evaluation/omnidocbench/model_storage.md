# 默认模型体积与推理耗时抽查

2026-12-13，Windows x64，Intel Core Ultra 9 185H。包括默认流水线按需使用的方向和印章模型，按十进制 MB 统计原始 ONNX 文件。合计不代表一次安装、一次下载或每页常驻内存。未计可选的 Table Transformer、SLANet Plus、运行库和字典。

| 模型 | 原文件 | 字节重排 + Zstd | FP16 存储候选 |
| --- | ---: | ---: | ---: |
| PP-FormulaNet Plus M | 593.91 | 409.61 | 298.63 |
| PP-DocLayoutV4 | 134.08 | 112.10 | 67.86 |
| LynxTSR 拆表 | 43.79 | 37.10 | 22.25 |
| LynxTSR 合并 | 4.19 | 3.58 | 2.14 |
| PP-OCRv6 Small 检测 | 9.88 | 7.23 | 5.01 |
| PP-OCRv6 Small 识别 | 21.23 | 17.34 | 10.74 |
| 方向分类 | 6.78 | 5.82 | 3.46 |
| 印章检测 | 4.83 | 4.09 | 2.51 |
| 合计 | 818.69 | 596.87 | 412.61 |

## FormulaNet Plus M 分词表压缩实验（2026-12-15）

参考 [BitesBytesLab 的 Core ML S 模型](https://huggingface.co/BitesBytesLab/PP-FormulaNet_plus-S-CoreML) 分开处理词嵌入和输出层。这里保留 RapidDoc 的 M 模型、完整词表、ONNX 接口和 FP32 计算。以下命令只生成离线测试文件，不修改模型目录。

```bash
python -m scripts.bench.onnx_storage_candidate --formula-vocab "$models/pp_formulanet_plus_m.onnx" build/vocab/pp_formulanet_plus_m.onnx
```

M 模型的词嵌入和输出投影各有 50,000 × 512 个参数。两个矩阵的前 8,192 个词条使用 FP16 存储，其余按词条对称量化为 INT8，各自保留 FP32 缩放系数。其他大权重沿用 FP16 存储实验。解码器内部用标准 ONNX 算子恢复 FP32，使原有 DirectML 和 WebGPU 编码器拆分仍可使用。量化有损，加载后可能展开权重，文件缩小不代表常驻内存或计算量同步减少。

使用 ONNX 1.17.0 生成的候选为 256,148,836 字节，SHA-256 为 `bc2178f0331b5447dd205834912654eefc1b2d5667b8d9e10af8c5a2de476855`。只换公式模型，八个 ONNX 文件合计约 480.93 MB，减少 41.26%。没有替换默认模型。

以同一后端原始 M 模型的完整 token 序列为基准，批量为 1。首批 24 张中，全词表 INT8 嵌入配合 INT4 输出投影（每块 32 个权重）仅 18 张一致。保留前 12,288 个词条为 FP16、其余嵌入 INT8 和输出 INT4 的版本为 24/24，文件 252.92 MB。为避免引入 MatMulNBits 依赖，后续选用上面的 256.15 MB 标准算子版本。

Windows CPU（ORT 1.24.4）首批 24 张和追加 48 张共 72/72 一致，覆盖 41 张 UniMER 和 31 张 OmniDocBench。另在 `jiaocaineedrop_jiaocai_needrop_en_1920.pdf` 上核对了 9 个公式及整页 Markdown，结果一致。DirectML（ORT 1.24.4）和 WebGPU（ORT 1.32.0）分别拆分编码器并用 CPU 解码，各抽查首批前 10 张，均为 10/10 一致。

CPU 6 线程关闭自旋，取首批前 10 张，先用第 1 张预热后计时全部 10 张。原版、候选、候选、原版依次为 14.024、13.298、14.233、13.007 秒，不含建会话时间。候选平均慢约 1.9%，差异小于轮次波动。输出一致率不等于有标注的公式识别准确率。

RTX 4090（ORT 1.23.0，CUDA，启用 maxindex）上对比了 120 张 UniMER、60 张 OmniDocBench 普通公式和 60 张困难公式。两批分别有 72/72、167/168 张完整 token 序列一致。预热后单张推理累计耗时为原版 77.194 秒、候选 77.345 秒，未观察到加速。

唯一差异出现在 `omni_hard_011` 的积分符号，两版均未完全还原标注。只压缩编码器或仅用 FP16 存储大权重就能复现差异。单独压缩解码器或两个词表矩阵时，输出与原版一致。以上定位只针对该样本。

另测了保留批归一化参数和小于 64 KiB 的卷积权重为 FP32 的版本（257.03 MB）。同一批 CUDA 样本中，积分公式恢复原版输出，但 `omni_hard_057` 出现新差异，仍为 239/240。未保留这项额外规则。两轮均未跑全量 CDM，不能据此认定精度无损。

## 精度边界

按 4 MiB 分块，Zstd 级别 3，普通压缩合计 621.83 MB。每块按字节位置模 4 重排后再压缩为 596.87 MB，节省 27.1%。8 个文件还原后 SHA-256 全部一致。本机 Python 解压与反重排合计约 2.04 秒，不含读写和哈希。未采用压缩包分发。还原后的磁盘占用和推理计算量不变。

参考 [Strange Lab 的 Table Transformer](https://huggingface.co/strangelab/table-transformer-structure-recognition-v1.1-all-fp16-onnx)，对至少 4096 字节的 FP32 权重尝试 FP16 存储，并插入 Cast 转回 FP32，保持计算接口。舍入误差无法恢复。当前默认表格模型为 LynxTSR。

- 公式使用本地 UniMER 和 OmniDocBench 混合裁图清单的前 12 张，ORT 1.24.4 CPU、4 线程，完整 token 序列 12/12 一致。两次单轮累计 20.92 秒与 20.03 秒，包含首次推理，不能证明提速。
- 表格使用 OmniDocBench 标注顺序前 64 张有效表格裁图，同机 CPU 比较网格、行列边界。仅替换合并模型 64/64 一致，仅替换拆表模型或两者一起换均为 62/64。按 0 起算，第 45 张有一条列边界偏移 15.10 像素，第 54 张从 14×5 变成 13×5，标注 HTML 共 19 行。单凭网格变化无法计算完整表格精度。
- [Rust 三页样本](rust_providers.md) 在 ORT 1.32.0 CPU 上同时替换公式、版面、OCR 检测与识别、拆表与合并后，三页 Markdown 与原始权重一致。方向模型仍用原版，印章未覆盖。小样本无法替代标注评测。候选哈希不同，现有依赖模型哈希的 GPU 拆图及自定义算子优化需另行验证。

## 官方 LynxTSR 半精度与 OCR 复核

[Torvexlabs 发布文件](https://huggingface.co/Torvexlabs/lynxtsr/tree/main)中的 FP32 拆表、合并模型与本地原版 SHA-256 一致。官方 GPU 拆表模型 `eyes_splitter_fp16.onnx` 为 22,310,888 字节，SHA-256 为 `668854607f6fa4b945b2b589ddde22696d2d3130858eababcd599a91484046b2`。其内部使用半精度，五个输出转回 FP32。自制存储候选仅将大常量压缩后转回 FP32 计算。三组均使用原版 head.onnx。

同一批 64 张裁图，每台机器各自用 FP32 作基准，按网格及行列边界完全一致统计。CPU 为 Windows ORT 1.24.4，CUDA 为 Linux RTX 4090 ORT 1.23.0，使用 I/O 绑定。

| 拆表模型 | CPU 一致数 | CUDA 一致数 |
| --- | ---: | ---: |
| 官方 FP16 | 59/64 | 61/64 |
| 自制 FP16 存储 | 62/64 | 63/64 |

官方版修复了第 45、54 张与基准的差异，但 CUDA 第 10、34、47 张的网格不同，第二遍复现。第 34 张由 47 行变为 48 行。两轮 GPU 单表中位耗时，原版为 10.72、10.62 ms，官方 FP16 为 16.16、10.62 ms。未见稳定加速。

另取前 24 张表在 CPU 测 PP-OCRv6 Small。自制 FP16 存储候选有 6 张检测框坐标变化，框数均不变。固定使用原版检测得到的 804 个裁图，识别文本 803 个一致。唯一差异为示意图被识别为“单”或“中”，两者都不符合图片内容。以上统计比较输出变化，不等同于标注精度下降。

## 速度

按 [SimdPaddleOCR 的同机交替测试方法](https://github.com/sdcb/SimdPaddleOCR/blob/main/docs/perf.md)，以 A、B、B、A 交替建会话。公式原版模型取上述前 10 张，每轮第 1 张预热，其余 9 张计时。禁用线程自旋，算子间线程数 1，运行 ORT 1.24.4 CPU。每组内 token 全部一致。

| 算子内线程数 A / B | A1 (s) | B1 (s) | B2 (s) | A2 (s) |
| --- | ---: | ---: | ---: | ---: |
| 4 / 8 | 8.144 | 6.727 | 6.265 | 8.047 |
| 自动 / 8 | 7.850 | 7.941 | 6.391 | 6.295 |

8 线程相对 4 线程节省约 20%，未超过自动线程配置。保留原设置。首张短公式单次 ORT profile 中，模型调用约 505 ms，Conv 事件累计约 253 ms，Loop 约 229 ms。Loop 包含内部节点时间，不可重复相加。建议进一步按公式长度评估编码卷积、解码 MatMul 及缓存拼接。版面和 OCR 可参考 [SimdPaddleOCR 的优化记录](https://github.com/sdcb/SimdPaddleOCR/blob/main/docs/perf/decision/doclayout-v4-perf.md) 检查 1×1 卷积、注意力和 Concat 的耗时，先确认 ORT 已做的融合。

## 原始模型的运行时优化

当前继续使用原始 ONNX 文件。只有整套权重的实际磁盘体积至少减少 40% 才考虑换模，按本页八个文件计算，目标为不超过 491,215,590 字节。压缩包大小和单个模型的减幅不计入这一门槛。

### 比较原始权重的线程数

通过 `--thread-grid` 指定可比较的线程数，自动加入运行库默认设置作为基准。每个候选在独立进程内运行，公式批量保持 1。建议使用常见业务页和易出错的回归页。输出配置仅适用于测试设备和模型路径。

```bash
python scripts/bench/rust_providers.py cpu a.pdf b.pdf --models "$models" --thread-grid 2 4 6 8 --check-pdfs regression.pdf --tune build/threads
```

本机使用原始模型和三页样本串行对比。各配置分别预热一次，计时一次。默认、4、6、8 线程热跑依次为 19.602、14.251、13.030、16.878 秒。6 线程耗时最低，较默认减少 33.5%。预热和计时轮的所有输出都通过逐页 Markdown 哈希比对。此结果仅用于本机选参，不改变其他机器的默认线程数。

### 比较线程忙等策略

可在同一次调优中测试 关闭和开启忙等两组配置。下例对默认线程数、4 线程和 6 线程分别测试两种策略，共启动 6 个进程，依次执行。每组先跑一次再计时两次。只有逐页 Markdown 哈希一致且热跑中位耗时较默认减少至少 5% 才切换配置。结果写入新目录，应用不会自动读取。

```bash
python scripts/bench/rust_providers.py cpu a.pdf b.pdf --models "$models" --thread-grid 4 6 --tune-spinning --check-pdfs regression.pdf --tune build/spin
```

当前 CPU 会话默认关闭忙等。单独复测旧策略可用 `--threads 6 --cpu-spinning`，对应 Rust Python 绑定的 `cpu_spinning=True`。

本机用原始模型，固定 CPU 6 线程，按默认、关闭、关闭、默认的顺序各起独立进程。每进程先预热一次，再计时两次。三页合计的热跑耗时如下。

| 策略 | 四次热跑（秒） | 中位数（秒） |
| --- | --- | ---: |
| 原版 ORT 默认 | 15.371、13.572、14.460、13.610 | 14.035 |
| 关闭忙等 | 11.274、11.414、11.342、11.543 | 11.378 |

关闭忙等后中位耗时减少 18.9%。含预热共 36 次逐页 Markdown 哈希均与原始 CPU 基线一致。该结果仅覆盖本机三个样本。此参数限定在 CPU 模式，避免影响自动选择设备。复用导出的配置时设置 `RAPID_DOC_DEVICE_MODE=cpu`，并确认模型路径与本机一致。

### OCR 识别回放

使用 Rust Python 绑定处理公开样本时，可临时设置 `RAPIDDOC_RECOGNITION_TRACE` 指向新的空目录。它会写入原始文字裁图和分批信息，可能包含文档敏感内容。采集结束后取消该环境变量，使用同一目录分别在新旧环境中回放。

```bash
python scripts/bench/ocr_replay.py "$ort" "$models/PP-OCRv6_rec_small.onnx" "$trace" --device cpu --threads 6 --runs 4 --output old.json
python scripts/bench/ocr_replay.py "$ort" "$models/PP-OCRv6_rec_small.onnx" "$trace" --device cpu --threads 6 --runs 4 --baseline old.json --output new.json
```

回放按调用编号和裁图编号排序，默认每批最多 6 张。计时包括 PNG 解码、预处理、推理、CTC 和返回结果转换，排除读取文件、PNG 编码、会话创建和首轮预热。报告校验模型和输入哈希，每轮逐张比较文字、置信度、字符编号和时间步。不同后端分别建立基线。

从三页抽取 12 组共 142 张裁图，按旧、新、新、旧顺序运行。候选改动包括批次缓冲区直接写入、分组查找最高分和分块检查有限值。以下是每轮处理全部裁图的中位耗时。

| 后端 | 每版计时轮数 | 原版 | 候选 |
| --- | ---: | ---: | ---: |
| CPU 4 线程 | 4 | 2.126 s | 2.146 s |
| CPU 6 线程 | 8 | 1.858 s | 1.911 s |
| WebGPU 4 线程 | 4 | 2.286 s | 2.359 s |

各后端的识别结果均与各自基线一致。候选在 CPU 和 WebGPU 上各跑两轮三页，Markdown 哈希均与原版 CPU 基线一致。三组耗时都未改善，因此撤回候选代码，保留原版推理路径。

## 已结束的实验

稀疏存储将八个模型的合计体积从 818.69 MB 降至 721.07 MB，仅减少 11.9%。单独裁剪 OCR 检测模型也不足以达到整套模型减少 40% 的目标。保留原始权重。

将公式投影移到循环外后，三页热跑平均耗时在 CPU 上由 14.022 秒增至 14.669 秒，在 WebGPU 上由 14.445 秒降至 13.872 秒。进一步预计算交叉注意力的键和值后，4090 上十页热跑中位耗时由 9.759 秒增至 9.994 秒。整页收益不稳定，已移除这两种改写。

## 公式算子耗时分析

准备文本文件 crops.txt，每行一个相对于清单文件的裁图路径，第一张用于预热。脚本先独立计时，再使用另一个会话记录前两个输入的 ORT 节点事件并核对输出。设备可选 cpu、cuda 或 webgpu。

```bash
python -m scripts.bench.formula_profile cpu "$models/pp_formulanet_plus_m.onnx" crops.txt --output build/cpu-profile.json
```

## Rust Python 绑定全页抽查

采用 OCRv6 Small、LynxTSR、PP-DocLayoutV4 和 PP-FormulaNet Plus M。每个进程按固定顺序跑两轮单页 PDF，计时包含预处理、推理和 Markdown 生成。以第二轮总耗时比较，逐页比对两轮 Markdown 的 SHA-256。未评估图片二进制、坐标或完整 OmniDocBench 分数。

本机 ORT 1.32.0、WebGPU 插件 0.6.0。取下述 10 页中索引 4、2、0，共 9 个公式和 8 张表。单位为秒，首轮含模型初始化。最后一列使用无损还原的权重，前两列使用原始文件。两轮均 3/3 一致。每种配置只启动一个进程，机器负载和缓存可能影响结果。CPU 首轮未见收益。

| 设备 | 默认首轮 / 热跑 | 4 线程首轮 / 热跑 | 4 线程、公式批量 4 首轮 / 热跑 |
| --- | ---: | ---: | ---: |
| CPU | 25.631 / 19.893 | 19.308 / 13.657 | 26.361 / 12.448 |
| WebGPU | 41.055 / 16.557 | 30.635 / 15.852 | 29.383 / 11.723 |

4090 使用原始权重，10 页以公式批量 1、8、8、1 交替测试。热跑依次为 9.328、8.394、8.033、9.326 秒，批量 8 平均耗时降低约 12%，两轮均 10/10 一致。增大批量可能占用更多显存，公式数量及长度会影响收益。

同一组 10 页单独替换 FP16 存储的公式模型，索引 6 的 LaTeX 中 `\mathbf` 变成 `\mathrm`，另有 `\boldsymbol` 被移除。单独换版面模型，索引 8 多了两个空格。一起换时两页都变化，批量 1 和 4 都能复现。保留这对候选用于回归，未替换正式权重。构建时从原始目录生成新目录，校验原始和候选哈希。

```bash
python -m scripts.bench.onnx_storage_candidate --pair "$models" build/compact
python scripts/bench/rust_providers.py cpu a.pdf b.pdf --models "$models" --output build/reference.json
python scripts/bench/rust_providers.py webgpu a.pdf b.pdf --models build/restored --threads 4 --formula-batch 4 --baseline build/reference.json --output build/trial.json --export-config build/webgpu.json
```

比较候选时额外传 `--compact-dir build/compact`。对 CUDA 可去掉 `--threads 4` 并改用 `--formula-batch 8`。输出不一致时仅保存计时报告并返回失败。通过后导出的配置包含本机绝对路径，设备由环境变量独立指定。

```python
import json
import os
from pathlib import Path

os.environ["RAPID_DOC_DEVICE_MODE"] = "webgpu"
os.environ["RAPID_MODELS_DIR"] = str(Path("build/restored").resolve())
from rapid_doc_rust import RapidDoc

engine = RapidDoc(**json.loads(Path("build/webgpu.json").read_text(encoding="utf-8")))
```

## 离线调优与独立回归

以下结果使用 Rust Python 绑定、原始精度权重。每个配置使用独立进程，首轮预热后再跑两轮，记录两轮总耗时的中位数。所有轮次的 Markdown 逐页比较 SHA-256。首次调优使用上面的三页或十页，不含后续发现的回归页。

| 环境 | 默认（秒） | 仅 4 线程（秒） | 4 线程、公式批量 4（秒） | 公式批量 4 / 8，默认线程（秒） |
| --- | ---: | ---: | ---: | ---: |
| 185H CPU，3 页 | 21.406 | 14.015 | 12.326 | — |
| 185H WebGPU，3 页 | 18.672 | 15.122 | 12.842 | — |
| 4090 CUDA，10 页 | 9.391 | — | — | 8.497 / 8.290 |

使用下列命令离线选择配置。第一组 PDF 参与计时，`--check-pdfs` 追加的文档只用于比对。设备、模型或样本改变后应在新目录重新测试。基准配置失败时终止，候选运行失败或任意一轮输出变化时淘汰，耗时降低不足 5% 时保留基准配置。评测不会在日常解析时触发。

```bash
python scripts/bench/rust_providers.py cuda a.pdf b.pdf --models "$models" --check-pdfs page-05746fc5-2045-4dea-94e7-4bbab648d702.pdf yanbaopptmerge_yanbaoPPT_2460.pdf --tune build/tune-cuda
python scripts/bench/rust_providers.py cpu a.pdf b.pdf --models "$models" --tune build/tune-cpu --threads-only
```

输出的 `config.json` 是 RapidDoc 构造参数，加载时应使用相同的设备环境变量和模型目录。`selection.json` 记录计时、选中项及淘汰项。使用 `--compact-dir` 调优须传入原版 `--baseline`，计时页与回归页的文件名和顺序都要匹配。

优先复现原版结果时，在 CPU 和 WebGPU 上可使用 `--threads-only`，仅比较默认线程与 4 线程，保持公式批量 1。本机三页热跑耗时分别下降 34.5% 和 19.0%。另对 yanbaopptmerge_yanbaoPPT_2460 单页比较原始权重默认参数与 4 线程、批量 4，本机 CPU 和 WebGPU 均通过两轮比对。

4090 上以原三页计时，仅追加 yanbaopptmerge_yanbaoPPT_2460 时批量 8 被淘汰，选择批量 4。追加上面命令中的两页后，首轮及一轮热跑均出现差异，批量 4 和 8 均被淘汰，保留批量 1。

### 混合精度候选

```bash
python -m scripts.bench.onnx_storage_candidate --mixed "$models" build/mixed
```

公式仅处理名称以 `linear_`、`Mul.3`、`m_bart_` 开头的权重，版面仅处理 `conv2d_`，沿用 4096 字节和有限值范围检查。两份文件分别为 436.44 MB 和 84.76 MB，含其余六个原始模型共 611.91 MB，减少 25.3%。在 4090 上启用公式图优化，原先 10 页的批量 1 和 8 每轮均与原版批量 1 一致。

本机 CPU 和 WebGPU 使用混合精度、4 线程、公式批量 4 时，原三页的第一份 jiaocaineedrop_jiaocai_needrop_en_1920.pdf 在两轮都出现 Markdown 差异。相同设置下使用原始权重的三页均通过。混合精度仍为实验选项。

另外按 OmniDocBench.json 原顺序排除原 10 页，选取含 4 至 12 个 equation_isolated 标注的页面（154 页），从索引 0 起每隔 15 页取一页，共 10 页。这些样本未参与选择混合精度权重。4090 以原版批量 1 为基准，以下差异在首轮和热跑均能复现。

| 权重 | 公式批量 | Markdown 完全一致 | 变化页索引（从 0 起） |
| --- | ---: | ---: | --- |
| 原始 | 4 | 9/10 | 2 |
| 原始 | 8 | 9/10 | 3 |
| 混合 | 1 | 7/10 | 5、7、9 |
| 混合 | 8 | 5/10 | 1、3、5、7、9 |

仅对索引 2、3 补测原始批量 2 时，索引 2 仍有变化。例如原始批量 4 在索引 2 出现公式上标和下标差异，混合精度批量 1 在索引 5 增加空格。字节差异不能直接换算成标注分数。优先使用原始权重，严格复现时保留批量 1。不同样本的排名和输出稳定性不同，不能把首轮结果直接作为默认设置。

## 复测示例

在仓库根目录使用安装了项目依赖和 onnx 的环境。候选应放到独立目录，禁止覆盖正式模型。包含实际裁图的路径按参数顺序传入。

```bash
python -m scripts.bench.onnx_storage_candidate "$models/pp_formulanet_plus_m.onnx" build/candidate/formula.onnx
python -m scripts.bench.formula_abba "$models/pp_formulanet_plus_m.onnx" warmup.png sample.png --threads 0 8
python -m scripts.bench.formula_abba "$models/pp_formulanet_plus_m.onnx" warmup.png sample.png --threads 4 4 --candidate build/candidate/formula.onnx
```
