# RapidFormula-M

默认配置使用 `rapid_formula_m`。原版可通过 `formula_config={"model_type": "pp_formulanet_plus_m"}` 选择。离线时可指定本地文件。

```json
{
  "model_type": "rapid_formula_m",
  "model_dir_or_path": "/models/rapid_formula_m.onnx"
}
```

模型为 143,920,097 字节的单文件 ONNX。下载校验使用 SHA-256
`780151a2ef4b176a94aad053a999ff1323bb19ac176fe354f2152ee01bb2f58e`。
无需下载或覆盖原版 M。程序只在内存中装配模型，Rust 负责图处理、缓存、验证解码和重试，算子由 ONNX Runtime 执行。Rust 推理不依赖 Python，无权重图模板随源码提供。

## 与原版 Plus-M 对比

RapidFormula-M 1.0.0 在 CPU、WebGPU 和 CUDA 上共用一个 ONNX 文件。与 PP-FormulaNet_plus-M 相比，权重文件缩小 **75.77%**。下表按 1 MB = 1,000,000 字节计算，不含运行库、CUDA 插件和推理缓存。

| 模型 | ONNX 文件 | 文件大小 |
| --- | --- | ---: |
| PP-FormulaNet_plus-M | `pp_formulanet_plus_m.onnx` | 593.91 MB |
| RapidFormula-M | `rapid_formula_m.onnx` | 143.92 MB |

### 公式裁剪识别速度

下表汇总同一套 RapidFormula-M 权重在开发阶段的测试。发布时补充了模型元数据，权重未变。各行使用不同测试环境或解码实现，倍数按该行原版总耗时除以优化版总耗时计算。最终安装包尚未在统一环境下重测所有后端。

| 后端 | 公式数 | 原版 Plus-M | RapidFormula-M | 耗时比 |
| --- | ---: | ---: | ---: | ---: |
| 服务器 CPU，4 线程 | 24 | 48.62 秒 | 11.33 秒 | 4.29× |
| WebGPU，RTX 4090 | 24 | 31.60 秒 | 6.06 秒 | 5.21× |
| WebGPU，Intel Arc 核显 | 24 | 75.50 秒 | 31.11 秒 | 2.43× |
| CUDA，RTX 4090，标注裁剪 | 2,066 | 585.44 秒 | 84.98 秒 | 6.89× |
| CUDA，RTX 4090，文档解析产生的裁剪 | 12,955 | 1,551.91 秒 | 322.08 秒 | 4.82× |

- CPU 和 WebGPU 使用相同的 24 张样本，包含 16 张纯公式和 8 张中文混排公式。服务器两列取自分轮计时，核显使用早期解码方案。小样本结果仅供参考。
- 2,066 张使用预处理后的输入，原版与优化版分别取自 CUDA 基线和 Rust 原生 CUDA 解码测试。优化版的单张中位耗时为 32.54 毫秒。
- 12,955 张包含单张预处理、推理和后处理，排除模型加载、预热和图片读取。优化版使用开发阶段的 PyTorch CUDA Graph。原版测速时有其他 CPU 任务并行运行，可能放大耗时差距。

### 公式裁剪识别精度

在 OmniDocBench 的 2,066 张标注裁剪上逐张计算 CDM，分数越高越好。两组按样本数加权得到总体均分。下表使用 CUDA 开发阶段的配对评分，独立于上面的 Rust 计时。

| 样本 | 数量 | 原版 Plus-M | RapidFormula-M | CDM 变化 |
| --- | ---: | ---: | ---: | ---: |
| 纯公式 | 1,973 | 96.892 | 96.963 | +0.071 |
| 中文混排 | 93 | 88.428 | 88.573 | +0.145 |
| 全部 | 2,066 | 96.511 | 96.586 | +0.074 |

变化量按未舍入的均分计算。纯公式有 8 张得分提高、8 张降低，中文混排有 1 张提高。中文混排样本较少，尚不足以判断其他文档上的提升幅度。

另一次 Rust 一致性测试中，RapidFormula-M 在 CPU、WebGPU 和 CUDA 上的 2,066 组输出 token 逐项相同。其中 5 张在三个后端都未生成结束符。

### 整页 PDF 解析

OmniDocBench v1.6 全量 1,651 页 PDF，Rust + CUDA，RTX 4090。耗时仅包含解析。两次测试之间还优化了 OCR、文件读取和页面处理流程，约 **2.08×** 的整体提速包含这些改动。

| 解析配置 | 综合分 | 公式 CDM | 表格 TEDS | 解析耗时 |
| --- | ---: | ---: | ---: | ---: |
| [原版 Plus-M](../evaluation/omnidocbench/results/overall_full_v4_lynxtsr_rust_default_20261216.csv) | 93.406 | 94.865 | 89.952 | 2,712.6 秒 |
| [RapidFormula-M](../evaluation/omnidocbench/results/overall_full_v4_lynxtsr_rust_rapidformula_20261219.csv) | 93.509 | 95.051 | 90.047 | 1,304.78 秒 |

整页评测还受版面检测、裁剪和预测匹配影响。详见 [OmniDocBench 全量评测与版本说明](../evaluation/omnidocbench/README.md#v4--lynxtsr-全量评测)。

## 导出与版本

魔搭仓库为 `RapidAI/RapidDoc`，分支为 `master`，文件路径为 `formula/RapidFormula-M/rapid_formula_m.onnx`。上传前执行 `python scripts/release/check_rapidformula.py /path/to/rapid_formula_m.onnx`。上传后不带参数运行同一脚本，确认公网文件与下载清单一致。

发布 Rust CUDA SDK 时勾选 `include_cuda`，使用已配置 CUDA 12 和自定义算子包的 Linux、Windows x86-64 构建机。普通 SDK 构建不包含 CUDA 插件。

用 `python scripts/rapidformula/unified.py input.onnx rapid_formula_m.onnx 1.0.1` 导出相同架构的下一版训练结果。已合并的单文件模型可以直接用 `rapidformula.set_metadata(model, version="1.0.1")` 更新版本后保存。导出工具保留原有的 `character` 词表。

两端从 ONNX 的 `metadata_props` 读取 `model_name=RapidFormula-M`、`architecture=rapidformula`、`architecture_version=1`。仅 `model_version` 随训练更新。自定义文件通过 `model_dir_or_path` 指定。发布新默认文件时同步更新两个下载清单的校验值。

v1 要求编码器边界、6 层解码器、15343 词表、位置嵌入和草稿预测头保持兼容。更换词表语义、张量布局或解码规则时必须升级架构版本。未标记或不匹配的图不使用专用解码器，能否直接运行取决于普通 ONNX Runtime 对原图的支持。

## 独立运行

```sh
cargo build -p rapiddoc-inference --release --example rapidformula --features cuda
target/release/examples/rapidformula /path/to/libonnxruntime.so /models/rapid_formula_m.onnx cuda 4 crop.png
```

### CUDA 解码

平台 wheel 和 CUDA SDK 的打包方式见 [CUDA 插件](rust-models.md#rapidformula-m-cuda)。以下为 Linux 单独编译示例。默认目标为 sm_89。示例使用服务器上的 CUDA 12.2 和 GCC 11。

```sh
NVCC=/usr/local/cuda-12.2/bin/nvcc CXX=g++-11 bash rust/rapiddoc-inference/native/build-rapidformula-cuda.sh
export RAPIDDOC_RAPIDFORMULA_CUDA_LIBRARY="$PWD/librapidformula_cuda.so"
```

只指定自己构建或信任的动态库绝对路径。插件使用 cuBLAS 和 CUDA Graph，按需覆盖 KV 缓存。Rust 仍负责多 token 验证、停止和重试。CUDA 编码器和交叉注意力投影仍由 ORT 执行。未设置时自动查找包内插件，显式指定的插件加载失败会报错。修改后需重新创建会话。

设备可选 cpu、cuda、webgpu。CPU 和 WebGPU 可省略构建参数 `--features cuda`。使用 WebGPU 时用 `RAPIDDOC_WEBGPU_LIBRARY` 指定匹配的插件。验证环境为 CPU/WebGPU ORT 1.32.0 和 CUDA ORT 1.23.0，CUDA 需要 CUDA 12 运行库和对应 cuDNN。仅验证过单卡。

最后一个参数换成样本数时，从标准输入顺序读取 384×384 单通道小端 FP32 归一化张量。每行输出耗时秒数和 token 数组。此模式不含图片预处理、文本后处理或文档组装。GPU 按需创建不同长度的解码图，首次遇到长公式时包含初始化开销。2560 个 token 或重复检测触发后，仅对未出现结束符的输出做一次缩边重试。图片接口还保留原有的去噪重试。

### CUDA 批量验证

Python 和 Rust 的文档解析共用 RapidFormula-M CUDA 批量解码插件。`formula_config.batch_num` 同时控制每批提交量和 CUDA 解码并行数，最多 32 路。设为 1 可关闭并行解码。超过 8 路需要支持 32 路的新版插件。CPU、WebGPU 和 Rust 逐图诊断不启用该并行解码。

例如，设置 `formula_config={"model_type": "rapid_formula_m", "batch_num": 32}` 即可启用最多 32 路。只有省略 `batch_num` 时才读取环境变量 `RAPIDDOC_FORMULA_CUDA_BATCH`（可选 1、2、4、8、16、32）。两者均未设置时默认 8 路。实际并行数受本批公式数量限制。

RTX 4090 上用 Rust 回放 2,066 张 OmniDocBench 公式裁剪时，8、16、32 路分别耗时 64.03、62.76、59.09 秒，显存占用约 1,664、2,210、3,282 MiB，LaTeX 均与单路逐条一致。该测试只覆盖公式裁剪，不代表整份 PDF 的加速幅度。

调用方的公式批大小决定一次可调度的裁剪数。回放时每页最多取 32 张，按面积从大到小调度，处理完恢复原顺序。编码器仍逐张执行。解码器每轮只同步一次，已完成的槽位可补入下一张，每条公式独立管理 KV 缓存、结束符和重复检测。每增加一个活跃槽位，缓存约增加 63.5 MiB 显存，分配后保留至解码器释放。

用 `python scripts/rapidformula/batch_replay_report.py reference.jsonl batch2.jsonl batch4.jsonl batch8.jsonl --csv report.csv` 检查回放。每行含 `page`、耗时秒数 `sec` 和以裁剪 ID 为键、LaTeX 为值的 `rows`。逐字比较，页面或公式集合不同会报错。

### 扫描公式与异常终止

Python 原生引擎和 Rust 的 RapidFormula-M 图片接口在缩放前检查白底、灰点、深色笔画占比和噪点分布。短边不足 64 像素、超过 200 万像素或笔画过淡的图片跳过预去噪。原版 PP-FormulaNet_plus-M 保持原有处理方式。

缩边重试后仍无结束符时，优先尝试去噪。若无法去噪且宽高比至少为 5、高度至少为 32 像素、总像素不超过 200 万，则尝试宽图恢复。有双侧横线和中央空隙时分左右两块识别，否则纵向拉伸至 1.5 倍。每块只解码一次，各块都正常结束且总长度合规才采用结果，否则保留缩边重试的输出。并排矩阵仍可能丢失结构或符号。

验证这条路径时，给 `rapidformula` 示例传入同一顺序的 PNG 文件列表，每次处理一张。各后端分别使用独立的空目录设置 `RAPIDDOC_DIAGNOSTIC_FORMULA_DIR`，核对 token、结束符和最终 LaTeX。测速时取消该环境变量。直接输入已归一化张量不会执行上述图片恢复逻辑。
