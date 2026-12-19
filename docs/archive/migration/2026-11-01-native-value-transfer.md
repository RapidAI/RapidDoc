# 原生 PDF JSON 数据传递优化

依据 [函数级诊断](2026-11-01-native-pdf-bottleneck-diagnosis.md)，调整原生事实收集、文档几何、表格候选、页面容器和行内文字准备的内部数据传递。

- 内部已有 JSON 树的对象字段使用私有 `value_object!`，通过 Value 的直接转换和复制组成对象，不再经过通用 Serialize/NumberValueEmitter 重建。任意 Serialize 类型和 JSON 字面量仍使用原 json 宏。
- 已拥有的行数组、规则数组、准备结果和页面大字段直接移交；不再 json 序列化后丢弃原树。
- 保持原候选、仲裁、分类、几何、异常与预算行为，保留 `arbitrary_precision` 和 `float_roundtrip`，没有按输入名称或内容绕过算法。

## 实测

相同 129 页输入、相同公开 API 原生规则参数、64 页窗口。每个版本在独立进程连续调用两次；无 cProfile/调用栈采样，保留两边相同的轻量阶段记录。

| 调用 | 修改前秒 | 修改后秒 | 总耗时下降 | 原生分析前/后秒 |
| --- | ---: | ---: | ---: | ---: |
| 首次 | 38.201 | 29.772 | 22.1% | 26.949 / 18.996 |
| 复用 | 38.202 | 31.069 | 18.7% | 26.891 / 19.905 |

原始结果：`build/value-transfer-{before,after}-20261101.json`。两次 Markdown 哈希均与修改前一致。此为一份原生规则工作负载、每版本两次调用，不是交替多轮基准；不外推到所有 PDF、模型扫描流程或峰值内存。本场景依然慢于之前约 12.55 秒的 Python 结果，未完成追平目标。

## 验证与交付

- 16、65、129 页完整公开输出快照与修改前严格一致，保留整数/浮点区别、全部字段及数组顺序；覆盖单窗口、跨窗口和多个窗口。
- 密集长表格一页完整快照一致；扫描、论文、印章默认模型共 6 组公开选页/单页窗口对照通过。
- 高精度大整数、负零、小数原始数字文本和未知嵌套字段的边界测试通过；271 组固定 Python 文字角色/脚注/行簇/脚本参考通过。
- 安装环境资源策略 5 项通过；额外从已安装包调用 4 组脚本参考，完整结果与 Python 一致。
- 构建 `build/value-transfer-20261101/rapid_doc_rust-0.1.0-cp310-abi3-win_amd64.whl` 并安装项目 `.venv`。已核对 wheel 与安装 `_native.pyd` SHA256 一致；现有 demo 可直接运行。

[历史复核脚本](https://github.com/RapidAI/RapidDoc/blob/0e0d4b2/scripts/migration/report_value_transfer_delivery.py) 使用当时的快照生成了 `build/value-transfer-delivery-receipt-20261101.json`。没有跑无关 Office、全 workspace、全 PDF 语料或 CUDA，也没有新增内存降幅结论。

剩余开销仍包括深层复制、逐行准备整页几何映射以及渲染；后续应基于新版再次定位，再推进借用上下文和内部结构化参数，不以取消规则或降低精度换速度。
