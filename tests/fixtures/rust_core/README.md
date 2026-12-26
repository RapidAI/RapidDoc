# Rust 日常回归样本

运行入口见 [Rust 测试说明](../../../rust/README.md)。这里的压缩 JSON 是固定输入与期望值，解压后可直接检查。用例从仓库内读取，缺失或损坏时应失败。更新时使用独立的 Python 参考实现核对内容，避免根据待测输出自动覆盖期望值。

| 样本 | 来源与范围 |
| --- | --- |
| `native-classification-*`、`native-contrast` | `scripts/migration/export_native_classification.py` 生成的 36 个小型 PDF 和 140 条分类规则，以及 `export_native_contrast.py` 的 295 组对照 |
| `native-rule-*`、`native-table-*`、`native-tiled-tables` | 同名的 `export_native_*.py`，保留候选扩展、标注、轨道、平局时的集合顺序和分块识别 |
| `limit-pages` | `native_table_owned_reference.json.gz` 的第 1、11 个样本，配合 10 pt 字号检查预算耗尽、错误传播和恢复 |
| `pdf-uris`、`pdf-vector-primitives`、`table-clusters` | 分别取自 `export_pdf_link_annotations.py`、`export_pdf_vector_primitives.py`、`export_native_table_rule_band_extra.py`，仅保留 URI、数值与线段合并、聚类数据 |
| `recognition-order` | `reconstruct_recognition_order.py` 与 NumPy 2.4.6，包含原生与禁用部分 CPU 指令后的排序和批次 |
| `legacy-post-ocr`、`legacy-table-merge*` | OCR 后处理和跨页表格。表格采用 `test_table_merge_continuation.py` 最初五个 HTML 对照，依次使用 `export_legacy_table_merge.py`、`_edges.py`、`_extended.py` 生成，共 412 例 |
| `table-direction` | `export_table_direction.py` 的方向决策及旋转像素用例，输入为 `export_table_text.py` 的 RGB 梯度图及其纵向版本。真实模型流程留给迁移组 |
| `rgb.png`、`scale2.onnx`、`scale3.onnx` | 自制 48 × 40 RGB 图片和两个单节点 Mul 模型。模型输入和输出均为 [1, 4]，分别乘 2 和 3，用于会话缓存与运行时验证 |

## Office 参考数据

`../office_rust_reference_068` 中的旧 DOC 样例已从按节分组改为按页分组。DOC 页高是估计值，Python 和 Rust 分配的页边界存在差异。以下用例固定 Rust 页边界，保留 Python 内容及顺序，用 Python 的 `union_make` 生成四种导出结果。它们验证分页回归和内容一致性，不代表两种实现分页完全一致。

- `docx_01.doc` 共 15 页。页眉页脚、列表、导航和图片分别按所在页分组。标题、列表、索引的逐页数量为 `[1,15,9,0,0,1,0,0,0,0,1,0,5,4,8]`。
- POI 的 `MarkAuthorsTable.doc` 正文分布为 `[13,9,14,19,13,15,15,5]`，`SimpleHeadThreeColFoot.doc` 为 `[3,2]`。重排后按页重建块索引。
- `docx_pagination.json.gz` 由 Python DocxConverter 读取旧样本中的原始包，使用 `export_docx_body_reference.py` 的图像归一化方式，补充五个文档分页和列表起始值。`office_output.json.gz` 中对应的导出也同步更新。

## 第三方库测试

`rust/vendor/lopdf-f64` 的加密 PDF 是空白页测试文件，使用空密码。字体路径沿用上游测试要求的 `Montserrat-Regular.ttf`，文件为 fontTools 生成的最小测试字体，不包含 Montserrat 字形。
