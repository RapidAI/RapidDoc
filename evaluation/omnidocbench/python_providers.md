# Python ONNX Runtime 设备对照

2026-12-13 测试。Windows 11 本机为 Intel Arc 核显，驱动 32.0.101.8243。CPU 和 DirectML 使用 ORT DirectML 1.24.4，WebGPU 使用独立环境的 ORT 1.32.0 和插件 0.6.0。Linux 服务器为 RTX 4090，ORT GPU 1.23.0。不同机器的耗时只能作为参考。

## LynxTSR 真实表格

取 OmniDocBench v1.6 中 458 页的 665 个未标记忽略的表格，按标注的外接矩形裁图。仅计时 `detect_grid`，包含第一次调用和校准，排除读图、初始化模型和 OCR。对每个表格的网格、行边界和列边界序列化后计算 SHA-256，与 CPU 逐个比较。

| 本机设备 | 中位数 (ms) | P95 (ms) | 665 表合计 (s) | 与 CPU 完全一致 |
| --- | ---: | ---: | ---: | ---: |
| CPU | 150.59 | 187.63 | 102.89 | 基线 |
| DirectML | 91.43 | 633.37 | 165.95 | 665 |
| WebGPU | 151.46 | 294.55 | 118.96 | 665 |
| auto（DirectML 拆表，CPU 合并） | 64.05 | 74.50 | 44.86 | 665 |

单看中位数会低估 DirectML 处理不同尺寸表格时的耗时。自动选择在本次测试中节省了约 56% 的网格识别时间。网格一致只说明与 CPU 输出相符，端到端准确率见 [OmniDocBench 评测](README.md)。

在各自的环境中将 `cpu` 替换为 `dml`、`webgpu` 或 `auto`，每次使用不同的输出文件。冷启动时将 `RAPID_DOC_CALIBRATION_DIR` 指向一个空目录。

```bash
python -m scripts.bench.lynxtsr_ep cpu --dataset /path/to/OmniDocBench --models /path/to/models/lynxtsr --output cpu.jsonl
```

## 本机 10 页端到端抽样

上述 458 页按图片文件名去扩展名后排序，从第 1 页起每隔 45 个索引取一页，取前 10 页对应的 PDF。使用 V4、LynxTSR、PP-OCRv6 Small 和 PP-FormulaNet Plus M，开启跨单元格 OCR，关闭规则表格和 DocVortex。统计十次解析调用的累计耗时，包含首次加载。输出包含 17 张表，以下各轮 Markdown 均与 CPU 逐字节相同。

| 本机运行环境 | 首轮 (s) | 新进程读缓存 (s) | 首轮 / 读缓存进程峰值工作集 (GiB) |
| --- | ---: | ---: | ---: |
| CPU | 100.9 | — | 2.10 / — |
| DirectML 环境，auto | 83.1 | 74.4 | 5.98 / 4.02 |
| WebGPU 环境，auto | 160.5 | 186.2 | 4.38 / 3.25 |

DirectML 环境下，OCR、方向分类和拆表使用 GPU，超宽文字识别、合并、版面和公式使用 CPU。WebGPU 环境下，所有参与校准的会话均选择 CPU。两个环境的 V4 原始输出均未通过浮点容差检查。运行库版本和公式模型拆分方式不同，缓存只减少重复校准，无法保证每次整页解析都更快。此处每种配置只跑一轮，无法代替全量精度评测。

## RTX 4090 同机抽查

沿用上面的 10 页、权重和解析配置。CUDA 使用已有 Python 3.10 环境，运行时设为 auto。WebGPU 使用独立的 Python 3.12 环境及 Linux x64 的 `[auto]` 依赖，运行时强制指定 webgpu，并限定 NVIDIA Vulkan 驱动。日志确认版面、OCR、公式编码器和 LynxTSR 两个会话均加载 WebGPU，公式解码器使用 CPU。

| 路径 | 10 页含首次加载 | 后 9 页合计 | 失败页数 |
| --- | ---: | ---: | ---: |
| CUDA | 22.33 s | 11.51 s | 0 |
| WebGPU | 31.50 s | 21.11 s | 0 |

17 张表格的 HTML 标签结构一致，9 页的表格 HTML 完全相同。7 页 Markdown 完全相同，另 3 页存在空格、公式粗体标记或文字识别差异。各跑一次，软件环境不同，不能由此推算全量得分。

另从两次 Python 全量评测中按文件名排序，取前 5 个表格标签结构发生变化的页面做裁图对照。在当前 CUDA 路径上仅将 LynxTSR 裁图从逐像素取框切回原先的 5 倍坐标换算，5 页均逐字节复现旧版 Markdown。这验证了裁图会改变输出，无法量化其对整体分数的贡献。

## 合成输入冒烟测试

每项预热一次后计时五次，单位为毫秒，取中位数。使用固定图片和模型封装接口。表格提供固定 OCR 结果，关闭方向检测和二次识别。印章使用无印章的负样本，仅覆盖检测。实际耗时随尺寸和输入内容变化。

| 模型 | CPU | DirectML | WebGPU | CUDA |
| --- | ---: | ---: | ---: | ---: |
| 方向分类 | 6.57 | 4.82 | 4.01 | 1.41 |
| OCR | 260.87 | 65.88 | 55.91 | 14.65 |
| 印章检测 | 113.52 | 91.74 | 124.44 | 22.56 |
| SLANet Plus | 37.20 | 43.05 | 36.42 | 9.09 |
| LynxTSR | 148.60 | 64.27 | 140.63 | 10.94 |
| PP-DocLayoutV4 | 383.36 | 266.20 | 687.68 | 17.09 |
| PP-FormulaNet Plus M | 246.23 | 362.79 | 338.76 | 27.68 |

```bash
python -m scripts.bench.model_ep cpu --models /path/to/models --runs 5
```

## CUDA 变尺寸回归

用同一对会话连续推理 5×6、4×3、9×8、1×1、6×3、5×6 网格，比较 CUDA I/O 绑定与标准 `session.run` 的拆表分数和合并输出。RTX 4090 通过。复现时将 `LYNXTSR_CUDA_MODELS` 指向包含 `eyes_splitter.onnx` 和 `head.onnx` 的目录。

在 RTX 4090 上使用相同代码、权重和上述 10 页输入，仅切换 LynxTSR 的 I/O 绑定与标准推理，两轮 Markdown 逐字节一致。与 Windows CPU 的输出比较，7 页逐字节一致，另外 3 页分别出现空格、公式粗体标记和单个汉字差异。两台机器的系统和运行库不同，无法据此将差异归因于显卡。

```bash
python -m pytest tests/test_lynxtsr.py -k cuda_binding
```
