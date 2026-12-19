# 迁移工具

这些脚本用于生成对照数据、验证 Python 与 Rust 的行为，以及构建部分 SDK。运行示例见 [demo](../../demo/)，发布流程见[发布说明](../../docs/publishing.md)。

| 任务 | 入口 |
| --- | --- |
| 准备语料、导出基线、核对结果 | [语料说明和命令](../../tests/migration/README.md)、[export_baseline.py](export_baseline.py) |
| 定位单项差异 | [audit_compatibility.py](audit_compatibility.py)、[绑定测试](../../bindings/python/tests/) |
| 验证公开接口和文档输出 | [accept_public_delivery.py](accept_public_delivery.py)、[accept_pdf_delivery.py](accept_pdf_delivery.py)、[accept_docx_delivery.py](accept_docx_delivery.py) |
| 测量解析耗时 | [profile_pdf_pipeline.py](profile_pdf_pipeline.py)、[其他测速工具](../bench/) |
| 构建语言绑定 | [Go](build_go_sdk.py)、[Java](build_java_sdk.py)、[Node.js](build_node_sdk.py) |

## 查找回归脚本

`export_*.py` 生成特定处理步骤的参考数据。文件名中的 `native`、`pdf`、`table`、`office` 等用于区分处理模块。可在仓库根目录按功能查找脚本和消费数据的测试。

```sh
git ls-files "scripts/migration/export_*block_order*.py"
git grep -n block_order -- scripts/migration bindings/python/tests
```

部分导出器互相导入，部分生成器会写入源码或覆盖参考数据。运行前查看脚本的输入与输出路径。历史验证条件见[迁移归档](../../docs/archive/migration/)。
