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

## 精度边界

按 4 MiB 分块，Zstd 级别 3，普通压缩合计 621.83 MB。每块按字节位置模 4 重排后再压缩为 596.87 MB，节省 27.1%。8 个文件还原后 SHA-256 全部一致。本机 Python 解压与反重排合计约 2.04 秒，不含读写和哈希。适合分发时压缩、首次下载后还原并校验、后续复用原文件。此处仅测数据帧，尚未接入下载器。还原后的磁盘占用和推理计算量不变。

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

### 在内存中移出公式投影

可在创建引擎前设置以下开关，默认关闭。原生 Python 和 Rust 引擎均支持。无需下载、转换或保存任何新模型文件。

```python
import os

os.environ["RAPID_DOC_FORMULA_PROJECTION"] = "1"
from rapid_doc_rust import RapidDoc

engine = RapidDoc(formula_enable=True, formula_config={"batch_num": 1})
```

仅对 SHA-256 匹配原版 PP-FormulaNet Plus M 的模型生效。CPU 将图像特征的固定矩阵乘法和偏置加法移到解码循环外。WebGPU 和 DirectML 在拆分后使用 CPU 解码器。图改写或解码器初始化失败时重试原图。CUDA 保留现有优化路径。设置为 0 或删除变量并重建引擎即可关闭。建议复用会话，初始化期间读取和改写完整模型会增加瞬时内存需求。

本机 185H、ORT 1.32.0，使用原始权重、4 线程、公式批量 1。Rust Python 绑定每种设置各建一个进程，首轮预热，再测两轮取平均。三页包含 9 个公式和 8 张表，所有轮次 Markdown 的 SHA-256 与基准逐页一致。另在 Python 直接调用路径上用 4 张公式裁图检查 CPU 和 WebGPU，输出 token 哈希也一致。

| 后端 | 公式阶段关闭 / 开启（秒） | 三页总耗时关闭 / 开启（秒） |
| --- | ---: | ---: |
| CPU | 6.126 / 5.776 | 14.022 / 14.669 |
| WebGPU | 6.771 / 6.081 | 14.445 / 13.872 |

CPU 的表格阶段在开启时有一轮波动，整页未见收益。WebGPU 首次对照和另一项基准重叠，表内仅采用串行复测。WebGPU 约节省 4% 的整页时间，样本较少，开关默认关闭。未对本次内存改写进行 DirectML 实机测试。

### 比较原始权重的线程数

通过 `--thread-grid` 指定可比较的线程数，自动加入运行库默认设置作为基准。每个候选在独立进程内运行，公式批量保持 1。建议使用常见业务页和易出错的回归页。输出配置仅适用于测试设备和模型路径。

```bash
python scripts/bench/rust_providers.py cpu a.pdf b.pdf --models "$models" --thread-grid 2 4 6 8 --check-pdfs regression.pdf --tune build/threads
```

本机关闭投影开关后，使用原始模型和上述三页串行对比。各配置分别预热一次，计时一次。默认、4、6、8 线程热跑依次为 19.602、14.251、13.030、16.878 秒。6 线程耗时最低，较默认减少 33.5%。预热和计时轮的所有输出都通过逐页 Markdown 哈希比对。此结果仅用于本机选参，不改变其他机器的默认线程数。

### 比较线程忙等策略

可在同一次调优中测试 关闭和开启忙等两组配置。下例对默认线程数、4 线程和 6 线程分别测试两种策略，共启动 6 个进程，依次执行。每组先跑一次再计时两次。只有逐页 Markdown 哈希一致且热跑中位耗时较默认减少至少 5% 才切换配置。结果写入新目录，应用不会自动读取。

```bash
python scripts/bench/rust_providers.py cpu a.pdf b.pdf --models "$models" --thread-grid 4 6 --tune-spinning --check-pdfs regression.pdf --tune build/spin
```

当前 CPU 会话默认关闭忙等。单独复测旧策略可用 `--threads 6 --cpu-spinning`，对应 Rust Python 绑定的 `cpu_spinning=True`。

本机用原始模型、关闭公式投影，固定 CPU 6 线程，按默认、关闭、关闭、默认的顺序各起独立进程。每进程先预热一次，再计时两次。三页合计的热跑耗时如下。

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

## 直接加载的稀疏 ONNX

以下文件保留标准 ONNX 接口，单文件可直接传给 ORT，不依赖外部权重、下载器、解压脚本或新增的自定义算子。原版目录和模型下载清单不变。下表统计磁盘上的 ONNX 字节数。

| 模型 | 原版 | 精简版 | 减少 |
| --- | ---: | ---: | ---: |
| PP-FormulaNet Plus M | 593,908,338 | 498,160,060 | 16.1% |
| PP-OCRv6 Small 检测 | 9,880,512 | 8,005,290 | 19.0% |
| 其余六个模型 | 214,903,800 | 214,903,800 | 0% |
| 合计 | 818,692,650 | 721,069,150 | 11.9% |

仅编码至少 64 KiB 且零值占比达到 10% 的顶层 FP32 常量。非零值保留原始位模式。正零、负零和非零各占一种标记，每五个标记存为一个字节。标准 ONNX 的 Gather、CumSum、Where 等操作恢复张量。生成阶段用 ORT 的 BASIC 图优化检查独立的常量子图，确认不再包含计算节点，并核对所有还原张量的形状和字节哈希。公式 104 个、检测 4 个张量全部通过。运行时需保留图优化以避免每次推理重复还原。不要据磁盘节省量推算内存或显存节省。

### 生成和使用

以下是维护者的生成命令。直接使用生成好的模型时，用户只需要传入两个文件路径。构建时使用 numpy、onnx 和 onnxruntime，输出路径需尚未创建。公式的中间文件只在构建时使用。

```bash
python -m scripts.bench.formula_invariant "$models/pp_formulanet_plus_m.onnx" build/projected-m.onnx
python -m scripts.bench.onnx_sparse_weights build/projected-m.onnx build/standalone/pp_formulanet_plus_m.onnx
python -m scripts.bench.onnx_sparse_weights "$models/PP-OCRv6_det_small.onnx" build/standalone/PP-OCRv6_det_small.onnx
```

```python
from pathlib import Path
from rapid_doc_rust import RapidDoc

root = Path("build/standalone").resolve()
engine = RapidDoc(
    formula_enable=True,
    formula_config={"model_dir_or_path": str(root / "pp_formulanet_plus_m.onnx"), "batch_num": 1},
    ocr_config={"Det.model_path": str(root / "PP-OCRv6_det_small.onnx")},
)
```

在当前版本的 Rust 绑定中按实际哈希识别两份变体，继续使用 CUDA 图优化和 WebGPU 公式拆分。公式模型包含下文的循环外投影优化。CPU 的 64 张表格抽查中，精简检测模型与原始模型的检测框完全相同。另有移除两个卷积层中未使用通道的实验版本（7,770,376 字节），同一组检测框也一致，但改变了卷积维度，未纳入上述组合。

### 两个精简模型一起替换的回归结果

公式批量 1，Rust Python 绑定。CPU 与 WebGPU 使用 4 线程，4090 使用自动线程。以下仅列出精简版的热跑时间，不同后端使用的样本和硬件不同，不能据此排名。

| 后端 | 页数 | 第二轮总耗时 | 两轮逐页 Markdown |
| --- | ---: | ---: | --- |
| CPU | 3 | 12.79 秒 | 全部一致 |
| WebGPU | 3 | 16.41 秒 | 全部一致 |
| CUDA 4090 | 10 | 37.62 秒 | 全部一致 |

CPU 单独对比原版和精简版公式模型（ORT 1.32.0，4 线程）。同一批 12 张裁图，第一张预热，其余 11 张按原版、精简版、精简版、原版顺序分别耗时 19.957、18.484、17.828、19.831 秒。平均从 19.894 秒降到 18.156 秒，降低 8.7%，所有轮次的 12 张 token 均一致。这是包含循环外投影的整体效果，不能单独归因于稀疏存储。精简版初始化时需要做常量折叠，短任务应考虑会话创建成本，长任务建议复用同一个引擎。

另在同一块磁盘按相同顺序单测会话创建，分别为 10.816、3.301、3.292、1.506 秒。首次文件读取波动较大。两者各自第二次创建时，精简版比原版多用约 1.79 秒。没有测量常驻内存，也未跑完整 OmniDocBench。

## 可还原的分发包

依赖 `zstandard`。在仓库根目录运行以下命令，输出路径需要尚未创建。

```bash
python -m scripts.bench.onnx_storage "$models" --pack build/rapid-doc-lossless.zip
python -m scripts.bench.onnx_storage build/rapid-doc-lossless.zip --unpack build/restored
```

ZIP 里是每 4 MiB 做字节重排后独立压缩的 Zstd 帧。需使用上面的还原命令，普通解压软件只能取出中间文件。打包和还原都对照当前版本的 `rust/rapiddoc-inference/models.json` 逐文件校验 SHA-256，校验通过后才移到目标路径。实测归档 596,869,901 字节，还原后 818,692,650 字节，8/8 哈希一致。只含表中权重，未改动默认下载流程。

### 逐块选择编码

加入 `--adaptive` 后，每个 4 MiB 块分别尝试直接压缩和按字节位置重排后压缩。保留较小的帧，编码标记也受 Zstd 校验和保护。高压缩等级使用最多三个工作线程。还原命令自动检测两种归档，保留对原格式的支持。

| 设置 | 归档字节数 | 相对原始体积减少 | 还原 SHA-256 |
| --- | ---: | ---: | ---: |
| 固定重排，等级 3 | 596,869,901 | 27.1% | 8/8 |
| 逐块选择，等级 9 | 576,517,276 | 29.6% | 8/8 |
| 逐块选择，等级 16 | 565,273,000 | 31.0% | 8/8 |

等级 16 的归档比原方案再少 31,596,901 字节，代价是打包耗时增加。以上是实测最小值，尚未确定无损压缩上限。解包后仍需要 818.69 MB。以下命令使用新路径以免覆盖原有文件。

```bash
python -m scripts.bench.onnx_storage "$models" --pack build/adaptive16.zip --adaptive --level 16
python -m scripts.bench.onnx_storage build/adaptive16.zip --unpack build/restored16
```

## 公式投影优化

原始 PP-FormulaNet Plus M 的 Loop 内有一个 MatMul 和紧随其后的 Add，输入是本次推理固定的编码器特征、权重和偏置。将这两步移到 Loop 之前后，每个输入批次只投影一次。权重精度、解码顺序和批量保持原样。模型仍是 593,908,338 字节。生成脚本校验原始模型和输出 SHA-256，不覆盖已有文件。

```bash
python -m scripts.bench.formula_invariant build/restored16/pp_formulanet_plus_m.onnx build/projected/pp_formulanet_plus_m.onnx
```

使用包含本次修改的 SDK，传入 `formula_config={"model_dir_or_path": "build/projected/pp_formulanet_plus_m.onnx", "batch_num": 1}`。WebGPU 的编码器在 GPU 上，投影和循环在 CPU 上。Python 与 Rust 的图拆分保留了循环隐式引用的投影结果。CUDA 保留已有公式图优化。下载清单和默认权重未变。

### 算子与 token 回归

准备文本文件 crops.txt，每行一个相对于清单文件的裁图路径，第一张预热。普通模式先独立计时，再使用另一会话记录前两个输入的 ORT 节点事件。`--compare-hoist` 使用原始、优化、优化、原始的顺序各建一次会话，核对全部输出 token 的哈希。以下示例使用 CPU，设备也可替换为 cuda 或 webgpu。

```bash
python -m scripts.bench.formula_profile cpu "$models/pp_formulanet_plus_m.onnx" crops.txt --output build/cpu-profile.json
python -m scripts.bench.formula_profile cpu "$models/pp_formulanet_plus_m.onnx" crops.txt --compare-hoist --output build/cpu-abba.json
```

四张裁图依次为 unimer_23726、unimer_06911、omni_general_007、omni_hard_000。CPU 和 WebGPU 使用 ORT 1.32.0，CUDA 使用 ORT 1.23.0。四张裁图的 12、66、124、57 个 token 在各设备优化前后均一致。CPU 的 MatMul.85 和 MatMul.0 是两项耗时高的单节点，WebGPU 编码器以卷积为主，CPU 解码器也有这两项矩阵乘法。CUDA 记录中卷积、矩阵乘法和 CPU 上的 Unsqueeze、Concat 都有明显开销。事件耗时包括调度开销，GPU 事件也可能异步执行，不能当成设备内核的精确耗时。汇总时排除 Loop、If、Scan 容器，避免与内部事件重复计数。

### 投影移出循环后的实测结果

只改投影位置，公式批量固定为 1。A 为原始模型，B 为投影移出循环的模型，按 A、B、B、A 顺序在相同设备运行。单位为秒。两次 A 和两次 B 分别取算术平均。

| 测试 | A1 | B1 | B2 | A2 | 原始均值 | 优化均值 | 耗时降低 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU 公式裁图 | 20.078 | 18.194 | 18.051 | 18.972 | 19.525 | 18.122 | 7.2% |
| WebGPU 公式裁图 | 22.701 | 18.281 | 18.126 | 22.315 | 22.508 | 18.203 | 19.1% |
| 4090 整页流水线 | 38.220 | 37.823 | 37.889 | 38.066 | 38.143 | 37.856 | 0.75% |

本机使用前述 12 张 UniMER 和 OmniDocBench 混合裁图，4 线程，第一张预热，只统计后 11 张推理。两种设备所有轮次的 12 张输出 token 哈希均一致。另用 Rust Python 绑定抽查前述 3 页，两种设备首轮和热跑均与原版 Markdown 一致。裁图收益不能直接推算整页收益。

4090 使用下文独立抽查的 10 页，Rust Python 绑定每次启动一个新进程，表中为第二轮的整页总耗时。四次进程的首轮和热跑均 10/10 Markdown 一致。CUDA 收益很小，尚不能证明不同文档上都能稳定提速。当前保留可选模型路径，未替换默认模型，未重跑全量标注评测。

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

在仓库根目录使用安装了项目依赖、onnx 和 zstandard 的环境。候选应放到独立目录，禁止覆盖正式模型。包含实际裁图的路径按参数顺序传入。

```bash
python -m scripts.bench.onnx_storage "$models/pp_formulanet_plus_m.onnx"
python -m scripts.bench.onnx_storage_candidate "$models/pp_formulanet_plus_m.onnx" build/candidate/formula.onnx
python -m scripts.bench.formula_abba "$models/pp_formulanet_plus_m.onnx" warmup.png sample.png --threads 0 8
python -m scripts.bench.formula_abba "$models/pp_formulanet_plus_m.onnx" warmup.png sample.png --threads 4 4 --candidate build/candidate/formula.onnx
```
