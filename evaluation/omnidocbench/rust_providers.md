# Rust Release 设备对照

## RapidFormula-M 运行检查（2026-12-18）

Linux 服务器，Rust 0.1.2 Release，CUDA 和 WebGPU 使用同一张 RTX 4090。CPU、CUDA 和 WebGPU 在 4 张纯公式和 4 张中文混排裁图上生成的 LaTeX 逐字一致。另用同一页含 20 个公式区域的 PDF 检查完整解析流程，三个后端导出的 Markdown 与图片一致。中间 JSON 的坐标、置信度和页眉空格存在差异。此次仅检查后端可用性，未测核显性能，也未验证全量跨设备一致性。

默认模型为 `rapid_formula_m`，另在 CUDA 上显式选择 `pp_formulanet_plus_m` 验证原版加载和整页解析。

## Windows 设备对照（2026-12-13）

2026-12-13，Windows 11，Core Ultra 9 185H，Intel Arc 核显，驱动 32.0.101.8243。通过 Python 绑定调用 Rust Release，CPU 和 auto 共用 DirectML 1.24.4 运行库。auto 已有校准缓存，版面、公式、OCR 和拆表选择 DirectML，表格合并和方向分类选择 CPU。

按下表顺序解析 OmniDocBench 的三个 PDF，共 8 张表。启用 PP-DocLayoutV4、PP-FormulaNet Plus M、PP-OCRv6 Small、LynxTSR 和跨单元格 OCR，关闭规则表格和 DocVortex。每种模式各开一个进程，同一实例连续跑两轮。计时范围为整页解析调用，首轮包含模型首次加载，不含生成校准缓存的耗时。

| PDF 文件名（省略末尾 .pdf） | CPU 首轮 (s) | auto 首轮 (s) | CPU 第二轮 (s) | auto 第二轮 (s) |
| --- | ---: | ---: | ---: | ---: |
| jiaocaineedrop_jiaocai_needrop_en_1920 | 14.91 | 17.20 | 9.80 | 7.10 |
| docstructbench_llm-raw-the-eye-o.O-Character%20Sheet%20-%20Form%20Fillable.pdf_2 | 7.55 | 2.56 | 7.47 | 3.01 |
| PPT_8076_MEYER_Chapter_2_-_Language_Change_page_012 | 3.06 | 1.61 | 3.39 | 2.15 |
| 合计 | 25.52 | 21.37 | 20.66 | 12.26 |

首轮第一张含公式的页面上，auto 比 CPU 慢 2.29 秒。第二轮三页累计耗时下降约 41%。样本很少，结果仅用于回归检查。

## 公式批量大小

第一张 PDF 含 9 个公式。auto 下设置 `formula_config={"batch_num": 2}` 或 4，各用新进程连续解析此页两次。默认值 1 引用上表结果，两次之间还解析了另外两页。

| batch_num | 首次整页 (s) | 再次整页 (s) |
| ---: | ---: | ---: |
| 1 | 17.20 | 7.10 |
| 2 | 16.43 | 8.54 |
| 4 | 19.19 | 6.36 |

16 份 Markdown 按页与 CPU 首轮结果比较，SHA-256 均一致。这不代表与标注完全一致。批量为 4 时第二次解析最快，但首次加载更慢，且仅测了一页，保留默认值 1。

同一核显使用 auto，单独调整公式模型 `engine_cfg.intra_op_num_threads`，每个进程连续解析第一张 PDF 三次。后两次整页平均耗时为默认线程数 7.44 秒、4 线程 7.13 秒、2 线程 8.43 秒、1 线程 10.11 秒。12 次输出与 CPU 一致。4 线程的差距较小，保留默认线程数。

## Windows Intel Arc 核显与 WebGPU

同样的三页和 Rust Release 绑定，独立进程使用 ORT 1.32.0 和 WebGPU 插件 0.6.0。CPU 基准也使用 1.32.0。每轮为三次整页调用之和，auto 第二个进程复用第一个进程的校准缓存。首次 CPU 基准期间另有模型结构分析，耗时可能受影响。

| 模式 | 首轮 (s) | 同进程第二轮 (s) |
| --- | ---: | ---: |
| CPU，首次对照 | 26.93 | 43.13 |
| CPU，单独复测 | 28.37 | 23.12 |
| auto，首次校准 | 113.28 | 28.05 |
| auto，新进程读取缓存 | 31.25 | 25.97 |
| 显式 webgpu | 41.90 | 25.10 |

这些运行的 Markdown 均与同版本 CPU 按页一致。auto 校准的 7 个会话只有公式编码器保留 WebGPU，解码循环、版面、OCR、表格拆分与合并、方向分类都使用 CPU。缓存命中后省去了重复计时，仍有加载模型和创建会话的开销。显式 webgpu 同样由 CPU 执行公式循环。各轮耗时波动较大，无法据此判断 WebGPU 在其他显卡上的表现。

PP-FormulaNet Plus M 的 ONNX Loop 已携带每层自注意力的键值及跨注意力状态。此前在 ORT 1.32.0 CPU 上以 4 线程测试 24 张公式裁图，将固定投影 MatMul.0 和 Add.20 移出循环后，平均耗时从 147.28 ms 升至 165.89 ms，输出相同。保留原图。

## Linux RTX 4090

使用启用 cuda 特性的 Rust Release、ORT GPU 1.23.0 和已有 CUDA 自定义算子库。与核显测试使用相同的三页、顺序和配置，版面、公式、两个 OCR 和两个表格模型的 SHA-256 均与本机相符。以下时间均为三页合计，每种模式独立启动进程。

| 模式 | 首轮 (s) | 同进程第二轮 (s) |
| --- | ---: | ---: |
| CPU | 14.92 | 12.42 |
| 改动前 auto | 8.13 | 4.46 |
| 改动后 auto | 8.38 | 2.42 |
| 改动后 cuda | 8.41 | 2.48 |

改动前 auto 已选择 CUDA，但仅显式 cuda 会优化公式和 OCR 计算图。现在两种模式可复用相同优化。auto 第二轮节省约 46% 的时间，首轮增加 0.25 秒。公式图省去一次重新序列化，但未观察到稳定的冷启动提速。每种配置只测两轮，auto 和 cuda 之间的小幅差距不能说明哪种更快。

对照同机 CPU，auto 和 cuda 两轮 Markdown 逐字节一致。模拟损坏的算子库后，auto 使用原图重试，两轮仍与 CPU 一致。此处只验证输出回归，未计算全量精度。

### 复现

在安装当前 Rust Python 绑定、配置好运行库的环境下，将前三行表格中的 PDF 路径按顺序传给脚本。Linux Bash 示例中 `pdfs` 为这三个路径组成的数组。脚本记录请求的模式，实际选用的后端和图优化以运行日志为准。

```bash
python -m scripts.bench.rust_providers cpu "${pdfs[@]}" --models "$models" --output cpu.json
python -m scripts.bench.rust_providers auto "${pdfs[@]}" --models "$models" --baseline cpu.json --output auto.json
python -m scripts.bench.rust_providers cuda "${pdfs[@]}" --models "$models" --baseline cpu.json --output cuda.json
```
