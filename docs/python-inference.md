# Python 推理配置

以下配置适用于 `rapid-doc`。使用 `rapid-doc-rust` 时请参考 [Rust 模型配置](rust-models.md)。

## 选择设备

在独立环境中安装 `rapid-doc[cpu]`、`rapid-doc[gpu]` 或 `rapid-doc[auto]` 其中一种。源码安装可在仓库根目录运行 `pip install -e ".[auto]"`，按需将 `auto` 换成 `cpu` 或 `gpu`。

| 环境 | `[auto]` 安装的运行库 |
| --- | --- |
| Windows x64，Python 3.11+ | DirectML，含 CPU 支持 |
| Linux x64/ARM64、Windows ARM64、macOS ARM64，Python 3.11+ | ONNX Runtime 1.32.0 和 WebGPU 插件 0.6.0 |
| Python 3.10 或其他平台 | 标准 ONNX Runtime，依赖仍须提供对应平台的包 |

安装选项决定依赖，设备变量决定运行时行为。`auto` 依次检查 CUDA、DirectML、WebGPU 和 CPU，选择首个候选，按模型验证会话，初始化失败时记录原因并回退 CPU。已装 `[gpu]` 的用户无需再装 `[auto]`。如需固定使用 CPU，请设置 `RAPID_DOC_DEVICE_MODE=cpu`。

`auto` 选中 DirectML 或 WebGPU 时，用每个模型的首次实际输入与 CPU 对照。输出通过一致性检查且耗时降低超过 10% 才使用 GPU。短耗时或差距较小时会复测并取中位数。首次校准会增加时间和内存开销，选择结果缓存 30 天。设置 `RAPID_DOC_CALIBRATION=0` 可跳过校准。显式指定设备和 CUDA 不做校准。校准结束后的推理错误不会自动重试。

可显式指定 `cpu`、`cuda:0`、`dml:0`、`webgpu` 或 `npu:0`。显式指定的 GPU 初始化失败会报错。需要单独选择发行包时可用 `[directml]` 或 `[webgpu]`。DirectML、CPU、CUDA 发行包共用导入名，请勿混装。WebGPU 在 Linux 需要 Vulkan 和显卡驱动，在 Windows 需满足 [D3D12 要求](https://pypi.org/project/onnxruntime-ep-webgpu/)。

加速覆盖 OCR、印章、版面、公式、表格和方向分类的 ONNX 模型。部分算子仍由 CPU 执行。SLANet 默认拆分为 GPU 编码和 CPU 解码，DirectML 和 WebGPU 下的 PP-FormulaNet 也采用这一方式。自定义会话沿用调用方配置。

通用 `py3-none-any` wheel 不含 CUDA 自定义算子。使用 CUDA 时默认保留标准 OCR 会话，显式要求原生算子时仍需提供对应库。该 wheel 的依赖仍需支持目标平台。

在项目根目录运行 `python -m scripts.bench.ocr_ep webgpu` 可检查实际执行算子的设备、预热后的推理耗时和相对 CPU 的输出差异。可选参数为 `cpu`、`dml`、`webgpu`、`cuda`、`cuda-ops`。基准使用固定形状的模拟输入，不计入预处理、后处理和会话初始化。

设备选择、校准缓存及 CUDA 配置示例见[参数说明](analyze_param.md)。自定义 CUDA 算子的安装和验证见[算子库说明](../native/onnx_ops/README.md)。

## 用 DocVortex 解析电子 PDF

对带文本层的 PDF，可使用规则恢复版面和表格。以下配置在扫描页或规则解析失败时回退到版面模型。

```python
from rapid_doc import RapidDoc

parser = RapidDoc(
    layout_config={
        "model_type": "pp_doclayoutv2",  # 扫描页和原生解析失败时的兜底模型
        "docvortex_mode": "rule",  # 电子版快速模式
        # "docvortex_mode": "rule_plus_s",  # PP-DocLayout-S 补公式、公式编号和印章
    },
    table_config={"rule_table_engine": "docvortex"},
)
result = parser("document.pdf")
```

`docvortex_mode` 默认为 `off`，此时直接使用 `model_type`。`rule` 优先用 DocVortex 解析电子版 PDF；`rule_plus_s` 额外用 PP-DocLayout-S 定位公式、公式编号和印章。配置 PP 版面模型作为 `model_type` 时，扫描页或 DocVortex 异常页逐页回退到该模型。只配置 `model_type="docvortex_rule"` 时保留原始 DocVortex 结果，不执行 PP 版面兜底，便于对比效果；没有原生版面结果的页面会为空。若同时设置 `docvortex_mode="rule_plus_s"`，仍会运行 PP-DocLayout-S 补充识别。表格优先使用 DocVortex 已生成的 HTML，或按表格区域恢复原生结构；未命中时使用现有表格模型。

[DocVortex 源码与迁移记录](../rapid_doc/_vendor/docvortex_core/UPSTREAM.md)

## 接入自定义模型

继承 [CustomBaseModel](../rapid_doc/model/custom/__init__.py)，实现 `batch_predict(image_list, **kwargs)`，按输入顺序返回字符串列表。将实例传入 `ocr_config`、`formula_config` 或 `table_config` 的 `custom_model` 字段，可单独替换任一模块。

以下示例使用 [PaddleOCR-VL 服务](https://www.paddleocr.ai/main/version3.x/pipeline_usage/PaddleOCR-VL.html#31-vlm)。版本和地址需要与已部署的服务一致。

```python
import os

os.environ['PADDLEOCRVL_VERSION'] = "v1.8"  # 支持 v1、v1.5、v1.6、v1.8，须与服务版本一致
os.environ['PADDLEOCRVL_VL_REC_BACKEND'] = "vllm-server"
os.environ['PADDLEOCRVL_VL_VL_REC_SERVER_URL'] = "http://localhost:8118/v1"

from rapid_doc import RapidDoc
from rapid_doc.model.custom.paddleocr_vl.paddleocr_vl import (
    PaddleOCRVLFormulaModel,
    PaddleOCRVLOCRModel,
    PaddleOCRVLTableModel,
)

parser = RapidDoc(
    ocr_config={"custom_model": PaddleOCRVLOCRModel()},
    formula_config={"custom_model": PaddleOCRVLFormulaModel()},
    table_config={"custom_model": PaddleOCRVLTableModel()},
)
```
