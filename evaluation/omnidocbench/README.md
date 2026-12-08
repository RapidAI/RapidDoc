# OmniDocBench 评测

从仓库根目录启动脚本。

| 脚本 | 用途 |
| --- | --- |
| `RapidDoc_end2end.py` | 用原生 Python 生成预测 |
| `RapidDoc_rust_end2end.py` | 用 Rust Python 绑定生成预测 |
| `RapidDoc_table_ab_eval.py` | 在固定 PDF 子集上比较表格配置 |
| `omnidocbench-eval.ps1` | 从 PowerShell 调用 Docker，为已有 Markdown 预测评分 |
| `generate_result_tables.py` | 从评分 JSON 汇总指标并生成 CSV |
| `review/review_eval.py` | 查看并对比历史评测结果 |

运行全量预测前，在对应脚本内设置输入、输出目录和模型配置。评分和汇总可以直接传入路径。

```powershell
.\evaluation\omnidocbench\omnidocbench-eval.ps1 -GroundTruth 'E:\Download\OmniDocBench\OmniDocBench.json' -Predictions 'E:\Download\OmniDocBench\full_omni_v4_rapid' -Results 'E:\Download\OmniDocBench\result_full_omni_v4_rapid'
python evaluation/omnidocbench/generate_result_tables.py 'E:\Download\OmniDocBench\result_full_omni_v4_rapid' evaluation/omnidocbench/results/overall_full_omni_v4_rapid.csv
```

已有的指标汇总 CSV 和新生成的汇总都放在 `results/`。原始 PDF、预测 Markdown、图片、评分明细 JSON 和日志放在外部评测数据目录。核对工具沿用 `pdfs`、`<预测目录名>` 和 `result_<预测目录名>` 的目录约定，详见[评测核对页面](../../docs/evaluation-review.md)。
