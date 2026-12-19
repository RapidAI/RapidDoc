# 开发与迁移记录

日常开发从[上游同步记录](upstream-sync.md)和[迁移工具说明](../../scripts/migration/README.md)开始。当前配置和发布流程见[解析参数](../analyze_param.md)、[Rust 模型](../rust-models.md)和[发布说明](../publishing.md)。

| 需要查找的内容 | 入口 |
| --- | --- |
| PDF、Office 的迁移范围 | [DocVortex 迁移](docvortex-core-migration.md) |
| Rust 各阶段的验证结果 | [迁移进度](rust-migration-status.md)、[兼容性检查](rust-compatibility-audit.md)、[运行环境](rust-runtime-matrix.md) |
| 模型优化与性能实验 | [模型实验索引](model-optimization-index.md)、[Python 性能记录](python-performance-followup.md) |
| 单次实验与验收 | [按日期归档的记录](../archive/migration/) |

历史记录中的模型、脚本、目录和测试结果对应当时的版本。部分实验依赖本机的 `build/` 快照，重新检出源码无法还原这些输入。
