# Rust 模型下载与目录

## 同步 Python 和 Rust 的模型配置

Python 运行时统一读取 `rapid_doc/model/common/default_models.yaml`，由 Rust 注册表生成。正文检测和识别共用 PP-OCRv6 small。其他 OCR 模型请提供本地 ONNX 路径。

修改共用 ONNX 模型时，先更新 `rust/rapiddoc-inference/models.json`，再运行 `python scripts/sync_model_catalog.py --write` 同步 Python YAML。不加 `--write` 会检查配置一致性、文件名和校验值格式，不需要本地模型。实际权重在下载及读取缓存时校验。新增模型时还需更新同步脚本的 `GROUPS`。注册表列出可下载的权重，各引擎支持的模型以对应的适配器为准。

## 设备选择（源码版）

Rust、C、Java、Go、Node.js 共用 SDK 的 `device` 字段。未指定时依次读取 `RAPID_DOC_DEVICE_MODE`、`MINERU_DEVICE_MODE`，默认 `cpu`。Python 绑定可在创建引擎前设置同名环境变量。

| device | 所需运行库 |
| --- | --- |
| `cpu` | ONNX Runtime 1.23+ |
| `cuda` 或 `cuda:0` | 启用 cuda 特性的构建、GPU ORT、CUDA/cuDNN。优化图还需要对应算子库 |
| `dml` 或 `dml:0` | Windows DirectML 运行库和兼容的显卡驱动 |
| `webgpu` | 支持插件的 ORT 和 WebGPU 动态库，已测试 1.32.0 + 0.6.0 |
| `auto` | 检查当前运行库的 CUDA、DirectML 支持，再查找 WebGPU 插件，否则使用 CPU |

已发布的 CPU 平台包不会自动下载 GPU 运行库。可通过 `RAPIDDOC_ONNXRUNTIME_LIBRARY` 指定 ORT 动态库，WebGPU 插件放在其同目录或通过 `RAPIDDOC_WEBGPU_LIBRARY` 指定。也支持 Python 的 `onnxruntime/capi` 和同级包 `onnxruntime_ep_webgpu`。同一进程只能加载一套 ORT，切换运行库需要重启进程。

内置 PP-FormulaNet Plus（S/M/L）和 SLANet Plus 在 DirectML 和 WebGPU 下使用 GPU 编码、CPU 循环解码。拆分只针对校验值匹配的模型，不修改磁盘上的 ONNX 文件。

仅 `auto` 允许初始化失败时回退 CPU。显式设置 CPU 专用会话参数时，自动模式使用 CPU。自动选中的 DirectML 和 WebGPU 会话会对首个实际输入进行输出对照，再各计时一次。任一耗时低于 5 ms，或 GPU 耗时在 CPU 的 65% 到 125% 之间时，再各测两次取中位数。耗时降低超过 10% 才保留 GPU。PP-DocLayoutV4 使用解码后的检测框、类别、顺序、方向、置信度和多边形校验，空白页推迟决定。首次校准需要额外 CPU 会话，DirectML 回退后仍保留原会话以避免影响其他模型。

选型结果默认保存到 `~/.cache/rapid_doc/calibration/`，可用 `RAPID_DOC_CALIBRATION_DIR` 指定目录。Rust 与 Python 使用独立的缓存文件，有效期 30 天。Rust 只保存 CPU 或 GPU 选择，不保存文档或模型输出。运行库、硬件、模型哈希和线程配置参与缓存键计算。目录不可写时继续在当前会话复用结果，缓存损坏或过期时重新校准。设置 `RAPID_DOC_CALIBRATION=0` 可跳过校准和缓存读写。

### 原生 SDK 的默认运行库（0.1.2 起）

普通用户直接引用对应语言依赖即可，不需要安装 Python 或执行下面的安装脚本。Windows x64 包含 DirectML 1.24.4，Linux x64/ARM64、Windows ARM64 和 macOS ARM64 包含 ORT 1.32.0 与 WebGPU 0.6.0，macOS Intel 保留 CPU。运行时设置 `device="auto"` 才启用自动选型。CUDA 仍单独分发。

Java 和 Node.js 由包管理器引入平台包。Go 在首次创建引擎时、Rust 在 Cargo 构建时，按发布版内置的 SHA-256 下载并校验对应平台 ZIP，包含 ORT、PDFium 和 GEOS。首次获取需要联网，后续可以复用缓存。该机制仅对包含发布哈希的新版本生效，已发布的 0.1.1 不变。

### 可选的外部运行库（开发、离线准备或替换默认后端）

从源码仓库运行以下命令准备一份独立的运行库，Rust、Java、Go 和 Node.js 可共用。安装工具使用当前平台上的 Python 和 pip 下载二进制 wheel，应用运行时无需启动 Python。建议使用 Python 3.12。输出目录必须尚不存在，安装不会替换当前 Python 环境里的 ORT。

```powershell
python scripts/release/install_ort.py auto --output D:\runtime\rapid-ort
$env:RAPIDDOC_RUNTIME_DIR = 'D:\runtime\rapid-ort'
$env:RAPID_DOC_DEVICE_MODE = 'auto'
```

```bash
python3 scripts/release/install_ort.py auto --output "$HOME/rapid-ort"
export RAPIDDOC_RUNTIME_DIR="$HOME/rapid-ort"
export RAPID_DOC_DEVICE_MODE=auto
```

安装命令的 `auto` 按平台选包，Windows x64 选择 DirectML 1.24.4，Windows ARM64、Linux x64/ARM64 和 macOS ARM64 选择 ORT 1.32.0 与 WebGPU 0.6.0，具体取决于对应 wheel 是否可用。也可以指定 `directml` 或 `webgpu`，离线安装追加 `--wheel-dir 目录`。工具只准备 ORT 和对应提供程序，仍需安装各语言 SDK。应用启动后的 `auto` 才会根据设备和实际模型耗时选择后端。CUDA 继续使用单独的 SDK 包。

在启动应用前设置 `RAPIDDOC_RUNTIME_DIR`，可指向运行库目录、含 `lib` 的 ORT 解压目录，或含 `onnxruntime/capi` 的环境目录。SDK 优先使用显式动态库路径，其次是调用方配置的目录、环境变量目录和随包运行库。只使用可信目录。选择 `auto` 不会下载 CUDA。Node.js 在未指定外部运行库时还会查找已安装的对应 CUDA 平台包。

```powershell
$env:RAPIDDOC_RUNTIME_DIR = 'D:\runtime\directml'
$env:RAPID_DOC_DEVICE_MODE = 'auto'
```

Windows x64 的部分 JDK 会优先加载自带的旧版 MSVC。实测 Oracle JDK 17.0.12 的 MSVC 14.36 与外部 ORT 1.32.0 存在崩溃风险。SDK 对已复现的二进制组合提前报错。Microsoft JDK 21.0.7 已通过 DirectML 和 WebGPU 抽查。如需继续使用旧 JDK，可在装有 Visual Studio C++ Redistributable 源文件的构建机上生成独立目录。以下两条命令选一条执行，输出目录必须尚不存在。

```powershell
# onnxruntime-directml 1.24.4
python scripts/migration/windows_ort_bundle.py --accelerator dml --ort-directory D:\dml\Lib\site-packages\onnxruntime\capi --output D:\runtime\directml
# onnxruntime 1.32.0 和同一环境中的 onnxruntime-ep-webgpu 0.6.0
python scripts/migration/windows_ort_bundle.py --accelerator webgpu --ort-directory D:\wg\Lib\site-packages\onnxruntime\capi --output D:\runtime\webgpu
```

将 `RAPIDDOC_RUNTIME_DIR` 指向生成的目录，清除指向旧 DLL 的 `RAPIDDOC_ONNXRUNTIME_LIBRARY` 和 `RAPIDDOC_WEBGPU_LIBRARY` 后重启。工具只移除 ORT 和 WebGPU 插件副本的嵌入式激活清单，校验代码段并记录来源哈希。副本不再保留原厂签名，原始 DLL、系统和 JDK 均不改动。此工具用于本地部署，不会将这些库放入 Python 通用 wheel。

## 模型文件

模型清单位于 `rust/rapiddoc-inference/models.json`，编译进 Rust 公共推理库。
模型查找、流式下载、SHA256 校验及失败清理由 Rust 完成，Python 仅传递参数。

默认配置的完整离线模型目录共 8 个 ONNX 文件，合计约 368.70 MB（不含运行库）。

```text
models/
├── pp_doclayoutv4.onnx
├── rapid_formula_m.onnx
├── lynxtsr_eyes_splitter.onnx
├── lynxtsr_head.onnx
├── PP-OCRv6_det_small.onnx
├── PP-OCRv6_rec_small.onnx
├── pp-ocrv4_mobile_seal_det.onnx
└── rapid_orientation.onnx
```

印章识别默认开启。印章检测使用 `pp-ocrv4_mobile_seal_det.onnx`（约 4.83 MB），文字识别复用 `PP-OCRv6_rec_small.onnx`。Python 和 Rust 均从模型缓存目录读取权重，缺失时按需下载。

新下载的 LynxTSR 文件直接放在模型根目录。原有的 `eyes_splitter.onnx` 和 `head.onnx` 在根目录或 `lynxtsr/` 子目录中校验通过后仍可复用。

默认原始模型目录为 `~/.cache/rapid_doc/models`。需要共享已有模型时设置：

```python
import os
os.environ['RAPID_MODELS_DIR'] = r'D:\CodeProjects\doc\RapidAI\models'
from rapid_doc_rust import RapidDoc
```

也可设置 `RAPIDDOC_MODEL_DIR`；前者优先。查找范围仅限指定目录，支持其下原有模型子目录。
不再扫描 Python 包、项目源码及构建目录。显式传入的模型路径仍优先，支持自定义权重。
已有同名文件必须通过校验才会复用；下载到独立临时文件，校验成功后发布，失败清理临时文件。
不生成优化后的 ONNX 磁盘缓存。

清单采用 `schema_version / defaults / models`：

- `models` 按具体模型 ID 区分模型，每项只保留 `filename`、`url` 和 `sha256`。
- `defaults` 将推理角色映射到模型 ID；默认仍为 V3 版面、M 公式及原有表格组合。
- 原有 10 个默认模型的文件名、ModelScope 地址、SHA256 均保持不变。
- V2、V3 版面，公式 S/M/L，以及 TATR 表格结构识别支持通过兼容参数切换。Plus-L 支持下载和独立检测，完整 PDF 流程按用户要求等待 XY-cut 阅读顺序接入。支持情况由实际代码决定，不在下载清单中另设状态字段。
- TATR 使用已上传的 `table_transformer_v1_1_all.onnx`；不下载其验证报告 JSON。

Python 安装包可通过 `rapid_doc_rust._runtime.CATALOG` 查看同一份嵌入清单。
`MANIFEST` 保留默认角色视图，供现有诊断及验收脚本使用。

首次使用需联网下载缺失的原始模型；已有模型只需将共享目录指向正确位置。
下载依赖的许可证随 wheel 收录于 `licenses/MODEL-DOWNLOAD-NOTICES.txt`。

## 模型切换

```python
from rapid_doc_rust import RapidDoc

engine = RapidDoc(
    layout_config={"model_type": "pp_doclayoutv2"},
    formula_config={"model_type": "pp_formulanet_plus_s"},
    table_config={
        "model_type": "table_transformer",
        "rule_table_engine": "docvortex_ocr",
    },
)
result = engine("example.pdf")
```

完整 PDF 版面默认使用 `pp_doclayoutv4`（OmniDocAI 权重，RapidDoc 前后处理），也可选择 `pp_doclayoutv3`、`pp_doclayoutv2` 或 `docvortex_rule`。
`pp_doclayout_plus_l` 可通过模型加载器与独立版面检测接口使用；其模型没有阅读顺序，Python 对应的 XY-cut 分支此前暂缓迁移，本次确认继续暂缓，因此不会拿检测框顺序替代阅读顺序。PDF 入口会明确提示这一限制。
公式默认使用 `rapid_formula_m`，可选 `pp_formulanet_plus_s`、`pp_formulanet_plus_m`、`pp_formulanet_plus_l`。

| 公式模型 | 模型目录中的文件 | SHA-256 |
| --- | --- | --- |
| RapidFormula-M（默认） | `rapid_formula_m.onnx` | `780151a2ef4b176a94aad053a999ff1323bb19ac176fe354f2152ee01bb2f58e` |
| 原版 PP-FormulaNet Plus-M | `pp_formulanet_plus_m.onnx` | `52afa60ff51ad66cd7840a74188a058fe99081e617d3bd780117a2d67d94f50d` |

两份权重可同时保留。Rust 调用方可以通过 `Config::default().formula_model("pp_formulanet_plus_m")` 选择原版。CPU、CUDA 和 WebGPU 共用同一份 RapidFormula-M 权重。

### RapidFormula-M CUDA

专用推理由 ONNX 内的模型名称和架构版本选择。相同架构微调后，用 `model_dir_or_path` 加载新版文件即可。文件大小和下载校验值不决定解码器。详见[导出与版本](rapidformula.md#导出与版本)。

Linux 和 Windows x86-64 的 Python 平台 wheel 和 Rust CUDA SDK 随包提供解码器，使用 CUDA 12、cuBLAS 和支持 CUDA 的 ONNX Runtime 时自动加载。解码器使用逻辑设备 0，编译目标从 SM 7.5 起。Python 原生引擎通过 ctypes 调用，文档解析仍由 Python 执行。CPU、WebGPU 和原版 Plus-M 不使用该插件。

纯 Python 通用 wheel 不带原生库。插件缺失或自动加载失败时，Python 保留 CPU 解码，Rust 使用 ONNX Runtime 解码。需要排查问题时，可将 `RAPIDDOC_RAPIDFORMULA_CUDA_LIBRARY` 设为空字符串禁用插件，或设为可信动态库的绝对路径。显式指定的库加载失败会报错。

维护者在源码目录打包时，先用 CUDA 12 工具包执行 `python scripts/release/build_rapidformula_cuda.py`，再构建 Python 平台 wheel。Rust SDK 的 CUDA 发布脚本在准备运行库时自动编译。
表格默认使用 [`lynxtsr`](lynxtsr.md)。可显式选择 `unet_slanet_plus`、`unet`、`slanet_plus` 或 `table_transformer`。设置 `table_config={"model_type": "unet_tatr"}` 时，有线表走 UNet，无线表走 Table Transformer。
各模型原有 `model_dir_or_path` 显式路径仍可使用。

`docvortex_ocr` 使用原生 PDF 规则优先；未接纳时尝试 OCR 整词和图像线段。
保留倾斜矫正、低置信度拒绝、物理外框与整词唯一占格校验；含已知公式、复选框、嵌入图片时不走 OCR 规则。
未接纳或规则恢复异常时回退所选表格模型。`use_rule_table=False`、`force_ocr=True` 仍可关闭规则捷径。
`use_word_box` 默认行为保持原状，未自动启用拆字。Rust 共享配置接受显式
`use_word_box=False`（以及空值），与省略参数一致；当前生产表格链路尚未接入
`True` 所需的原生及 OCR 字符框拆分，不会把启用请求静默当作关闭处理。

现有 CUDA 图优化继续按已验证的默认权重哈希启用；新增模型先使用原始 ONNX 图，不套用其他规格的图改写。

可选的备用模型与文字回退配置见 [表格回退](table-fallback.md)。独立 Python 和 Rust 接口配置一致，两个开关均默认关闭。
