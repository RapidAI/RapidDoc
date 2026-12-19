# RapidDoc 上游同步与开发进度

## 2026-12-19 增量核对

### 本地提交审查范围

本轮按提交标题、说明和相关源码筛选了 DocVortex `4d3a519..642dbf7` 的 13 个非合并提交，以及 MinerU dev `543e88a7..f19a723f3` 的 38 个非合并提交。下文的历史完成度只适用于当时的计划。筛选范围包括发布、构建、文档和其他产品的变更，不能用提交数量计算功能覆盖率。

| 范围及上游提交 | RapidDoc 当前证据 | 处置与验收 |
| --- | --- | --- |
| [DOCX #55](https://github.com/myhloli/DocVortex/issues/55) · DocVortex `db35cd7` | Python 与 Rust 顺序维护默认、首页、偶数页的页眉和页脚，复用解析结果。同页取首节，后续连续节更新继承来源 | 两端均验证 4,960 节合成样本、共享与空定义、显式重置、内容控件和连续节。未使用报告者原件 |
| 原生 PDF 表格 · DocVortex `db05c8e`、`c608360`，MinerU `bc86a8249` | #5879 的 15 张原生表已复测，见下。普通正文仍单独处理不可见 OCR 层 | 已验收表格路径。正文遇到遮挡、嵌套 Form 或透明 OCR 层时单独验证 |
| 模型表格 · MinerU `54299aa2a`、`549f7af40` | 已有跨格重读、空列保护和方向检测。上游还有遮图保线、占用单元格冲突检查、短横线恢复和复用检测多边形 | 对扫描表和原生回退表分别验证，检查误填空格、误合并、重复 OCR 和 TEDS。不可用 #5879 原生表代替 |
| 旋转表注、竖排空格 · MinerU `4526ca942` | Python 和 Rust 已按源字符序号、旋转方向和行框位置恢复单独成行的零面积英文空格。Python 回放 MinerU `demo/pdfs/demo1.pdf` 第 5 页表题、表注，均与预期一致 | Python 相关测试 30 项、Rust 页面组装测试 24 项通过。覆盖 90°、270°、错列、换行、缺字、中文。扫描件方向暂未调整 |
| 行内公式 · MinerU `4526ca942`、`056fe3c09`、`549f7af40` | 已有左右截断重试、扫描去噪和分隔符处理。上缘残笔裁切、低分小公式转 OCR 与现有逻辑不同 | 两个策略分别测试。检查上标、上划线、负号、单字符公式及中文混排，分别统计公式 CDM 和表格 TEDS |
| 加载与并发 · MinerU `549f7af40`、`9e5de375a`、`5f9b70e18`、`202f24e14` | 两端有模型摘要校验路径，未量化重复读取。上游部分后端允许 OCR 与表格结构并行 | 先记录实际读取次数和冷启动时间，保留完整性校验。再按后端评估并发、显存、顺序和错误传播 |
| 长图、图片导出 · DocVortex `72cf7a8`、`e46e08e`，MinerU `67d342413`、`dbee2025d` | 两端已有按长宽比分页的条件。无损 WebP、LaTeX 导出 PNG 和页内图片链接会改变输出约定 | 分页先补大图边界测试。图片格式与链接作为可选功能，默认输出保持不变 |
| 硬件及模型 · MinerU `6a5646890`、`5b95644e6`、`258c0e851`、`f9809bce2`、`6fa489226`、`3da98d909`、`b6cc48a53`、`f4b8fa062`、`abd168a4b` | RapidDoc 有独立的 V4 权重、LynxTSR、RapidFormula-M 和设备选择。Torch Plus-M 的长序列策略只涉及选用该模型的路径 | 不整体替换默认配置。TF32、DirectML、MPS 和 Torch 分别在适用硬件验证 |
| 小页放大 · DocVortex `8621873`，MinerU `ce14911bf` | 既有对照实验出现精度下降 | 保持默认关闭 |

下一项只在有扫描件样本时验证旋转表注与邻表归属。将上述第 5 页的两个框渲染后单独送入 PP-OCRv6 small，逆时针回正的平均字符置信度为 0.797 和 0.584，顺时针为 0.999 和 0.993，后者文字正确。此实验使用已知框，未验证自动判向。Python 的 OCR 裁切早于表格识别，需验证能否在识别前复用表格方向，并排除相邻双表和普通竖排。

暂不移植数字表短横恢复。上游规则在合成的 3×3 数字表中将两个中文“一”都替换成了“—”。已有的空格内墨迹重读保留。

行内公式上缘裁切暂缓。单独调用上游裁图函数，在黑白合成图上通过 8 个上游场景，但宽 3 和 20 像素的笔画跨过上边界、下方隔两行空白时，框内两行笔画都会被裁掉。需先用真实公式区分上一行残笔和本行上标、上划线。

其余发布、依赖、CI、WebUI、Doclib、上传目录及 vLLM 变更不纳入本轮解析算法移植。上游更新时保留未验收项，分别记录 Python、Rust 的实现、回归样本和实测结果。

对照 MinerU `f19a723f3` 和 DocVortex `642dbf7`，在 RapidDoc `eeb55c4` 的本地工作区验证以下改动。

### [MinerU #5879](https://github.com/opendatalab/MinerU/issues/5879) 原生表格换行与字符可见性

- 对照 DocVortex `db05c8e`、`c608360` 和 MinerU `bc86a82`。Python 和 Rust 在单元格内按局部基线、字高、横向重叠和格边判断换行，正文、字符来源和上下标判定使用一致的读序。Python 原生表格启用可见字符几何，Rust 复用已有的 `read_visible_geometry`。常规正文仍保留不可见 OCR 层。
- 复用 6 份附件的 RapidDoc 版面框，9 页、15 张表、1,045 个单元格。两端原生表格 HTML 均与 DocVortex 0.8.13 开启 `visible_only` 后逐表一致。相较原输出修复 16 处文字乱序或混入隐藏文字、25 处金额末位误标为下标。未重新执行版面推理或跨页拼接。
- Python 本机从内存读取 PDF，计入表格页面准备和 HTML 恢复，预热后每版计时 6 次。15 张表合计中位耗时从 `eeb55c4` 的 0.923 秒增至 1.081 秒，平均每页增加约 18 毫秒。这是表格阶段的测量，未测整份文档或 Rust 的速度变化。

### 其他增量

- Python 和 Rust 常规 PDF 字符读取在去重前排除完全位于简单裁剪框外的字形。仅检查顶层文字对象、单条四段或五段路径的外接框。保留部分可见字形，不按透明度或不可见渲染模式直接删除 OCR 层。未覆盖嵌套 Form、遮挡或复杂路径。
- 原生表格单元格内，如果相邻列使两行合成一行，依据字高、基线和格边恢复缩进续行顺序。只修正格内阅读顺序，保留全表字形归属。回归覆盖单字、多字、缩小字形及缺少基线的情况。
- [自适应 DPI 子集对照](../../evaluation/omnidocbench/README.md#自适应-dpi-子集对照)曾有总分下降，继续默认关闭。未引入上游的极小页长边 1600 像素策略。沿用现有 Unicode 局部修复、行内公式分隔符和符号映射。
- 本地 Python 对照 16 份 PDF 共 39 页，字符及源索引一致。交替测量四轮，裁剪检查平均增加约 2.5 ms/页，仅计字符提取。下一步可在真实裁剪和换行样本上验证端到端收益，未重跑全量。

## 历史记录

更新于 2026-12-12。本轮旧版断言已分版本核对。Python 370 项、Rust 五包 389 项、Rust 集成 8 项通过，本轮执行范围内无失败。Rust 另有 4 项原有忽略测试。

## 接手时先看这里

- 直接在 RapidDoc 主目录的 `main` 分支开发。记录时 HEAD 为 `04f9793`，下表包含尚未提交的改动。换机器或只检出该提交时，先确认这些文件是否齐全。
- 先执行 `git status --short` 和 `git diff --stat`，另查标为 `??` 的新源码和测试。保留本地修复，按功能对照上游，避免整目录覆盖。
- 本机对照仓库为 `D:\CodeProjects\doc\MinerU`（4.4.4 发布后，`543e88a7`）和 `D:\CodeProjects\doc\DocVortex`（0.8.7，`4d3a519`）。这些版本标记本次检查的范围，RapidDoc 仅选取部分功能。详见 [DocVortex 引入记录](../../rapid_doc/_vendor/docvortex_core/UPSTREAM.md)。
- OmniDocBench V4 历史参考分为 Python **93.341**、Rust **93.350**。本轮 Rust 全量复测为 **93.362**，与像素裁图基线持平。评分记录见[评测文档](../../evaluation/omnidocbench/README.md)。

## 2026-12-12 旧计划进度估算（仅供历史参考）

按开发和回归工作量估算，上次约 96%。维护者的最终评测单列。进度不代表准确率或测试通过率。

每轮结束时更新本文档并向用户列出总体进度、已完成、待完成（按优先级）、验证结果和风险。标明本轮变化，区分部分实现与验收通过。

## 已完成的功能与验证范围

| 功能 | 工作区进度 | 回归时重点检查 |
| --- | --- | --- |
| PDF 错误字符映射 | 两端已实现局部 OCR，对照 MinerU `cc953062`、`2a6d5621` | 仅重识别受影响的横排文字，低于 0.8 保留原文，正常文字不变 |
| 复合表格 | 两端已实现外框过滤，对照 MinerU `7598fc41` | 独立子表有明显间隙时去外框，紧邻切片保留外框 |
| 单元格断行 | 两端新增 `cell_boundary`，用于 LynxTSR 和跨页续表 | 负数、连字符、网址及显式空格在两条路径中处理一致 |
| 原生版面覆盖率 | 两端已实现可选比较，默认关闭 | 纯文字页覆盖不足才比较 PP 结果，避免误替换含表格、图片或公式的页面 |
| Word 与 PDF 符号 | 两端已接入已知符号映射，参考 DocVortex `02a8403`、`98c3086` | 核对 DOC/DOCX 表格内符号顺序，保留显式 Unicode 和未知字体原文 |
| XLSX | Python 增加异常属性修复，两端限制图表范围，部分采用 `67d5fee` | 超大图表范围不展开，空单元格不被批量创建，保留本地区域发现，合并跨度裁到输出区域内 |
| PDF 与长图分页 | Python 增加 PNG 分带解码、PDF 读取失败回退和位图释放，约束 `pypdf<7.3` | 核对像素、透明背景、无安全切点时的整页保留及异常退出后的资源释放 |
| 图表标注 | 双端根据 PP 的 figure_title 和 vision_footnote 标签、列对齐及间距判断归属 | 跨栏、重叠、多个可能归属时保留正文。图注与图脚注分开，保留分组编号 |
| PDF 字形恢复 | 双端核对嵌入式 TrueType Symbol 的 post 2.0 字形名，Python 增加 fonttools 依赖 | 字形冲突或存在明确编码时不强行映射。Rust 未完整移植 Python 的 Type1 路径 |
| 小页放大 | 两端支持 RAPIDDOC_PDF_AUTO_UPSCALE=1，默认关闭 | 检查最多 256 个对象及 15 层 Form，纯扫描页受图像有效 DPI 限制，自动提升上限 320 DPI |

参数与适用条件见[解析参数](../analyze_param.md)。历史迁移过程见[核心迁移计划](docvortex-core-migration.md)。

## 后续任务与验收条件

1. **模型与版面。** 表内公式中的拉丁字母 v 可能被识别为希腊字母 ν。避免无条件替换合法符号。仍需扩展复杂扫描件和无显式空格的代码缩进样本。
2. **长文档和资源。** 合成用例通过，待验证真实连续跨页长表和小页自动放大在完整数据集上的耗时与准确率。连续跨页表仍会移动后续行。
3. **历史样本。** 独立重建的 NumPy 样本与原始迁移样本不同。4 项原有忽略测试涉及外部输入、诊断和缺失的参考数据。
4. **交付评测。** Rust 全量已完成。Python 已复核 14 页真实样本，待同配置全量复测。

## 最新回归结论

- 本机 MinerU 543e88a7 的 mineru/backend/analysis/pdf/images.py 优先使用调用参数，其次为 MINERU_PDF_AUTO_UPSCALE，再继承 DocVortex 4d3a519 的 DOCVORTEX_PDF_AUTO_UPSCALE。无配置时默认开启，基础 200 DPI，上限 320 DPI。RapidDoc 继续默认关闭，以保留原评测条件。当前对超限、无法判定的对象更保守，保留基础 DPI。
- PP-DocLayoutV4 模型按项目清单验证 SHA256 后在本机 CPU 运行。双端公开 API 的论文页、small_ocr 扫描页和并排双表内容列表完全一致。研究报告第 2 页图 1 至图 6 均归属正确，仅 img_path 不同。LynxTSR 强制 OCR 正向和 90° 合成表格的 21 个单元格 HTML 一致，旋转页的图片路径有差异。此组关闭独立公式模型。
- 原长表分页可在紧凑表格中间切开，已保护可容纳在目标页内的多段描边路径。共享 long-table-panels.pdf 6 组 48 行在两端按序保留，无重复或遗漏。共享 small-page-dpi.pdf 覆盖扫描图、透明文字层、边框和 Form 变换。
- 版面历史差异源于 OpenCV 4.11、4.13、5.0 的最小外接矩形和轮廓简化。独立运行旧 0cef040 后处理，使用相同 56 组掩膜并校验来源和每组输入 SHA256，3 个版本合计 168 组输出通过精确对比。4.11 的旧文件另存 layout-polygons.untagged，原文件只补版本元数据，4.13 和 5.0 各自独立保存。新版 Rust 绑定识别 opencv411，发布需同步更新 Python 和原生库。
- 缺失的排序样本使用 scripts/migration/reconstruct_recognition_order.py 和 NumPy 2.5.5 在本机独立构造，228 组原生和禁用 X86_V3 的标量排序及批宽度通过。仅在两个文件均不存在时可执行，记录来源为 reconstructed。
- 重放 4 项旧样本的首处差异，当前 Python 也输出 R0C0 与 R1C0 间的空格、保留不带上标的拼接和粗斜体。见本机 output/sync-confirm.log。未据此判定后续所有样例都正确。
- 比亚迪财报历史表格断言失败后，重新跑了当前 Python 原生解析。与 Rust 此次实际结果对照，两端均 9 页，12 张表的 HTML 全部一致，包含旧断言失败的第 3 页。见 output/sync-byd.log。当前两端均将非正字体权重设为 -1，对未旋转独立公式标记 native_display_formula，历史样本分别期待 0 和缺少该字段。

## 失败原因与复现

- 旧版参考按原版本保留。当前 Python 独立重放，11 组预期差异存放在 tests/fixtures/current_python。Rust 测试先检查原路径与原值，再应用指定输出差异，仍比较完整结果。保留旧版输入和错误路径，未将失败项设为忽略。
- 已核实 5 处公式标记、表格空格与样式，以及一项候选拒绝原因变化。PDFium 字体权重还依赖动态库，系统 Python 的宋体样本为 400，项目 .venv 的 PDFium 151.0.7891.0 与 Rust 均为 250。两端使用同一库时，研报 6 张图和旋转表格 1 张图的尺寸、RGBA SHA256 均一致。
- XLSX 旧基准来自 0.6.8。当前 Python 转换器按 Excel 格式显示布尔值、数字和日期时间。对齐参考后发现 Rust 的实际缺陷，修正 ISO 时间、1900 日期序号 60、越界日期及常规数字格式。保留 1904 年历和累计时长的区别。
- 历史 native-pdf-document 的合成 raster.pdf 与元数据中的文件哈希不同。使用本机原有文件重跑双端，收集结果差异只有字重。没有改写旧哈希，也未证明文件字节与当年的相同。

本机保留 build/migration 旧输入和 .venv，以下命令向新目录重放并校验工作区中的参考差异。重放目录应当不存在。

```powershell
$replay = "output/replay-" + [guid]::NewGuid().ToString("N")
.venv/Scripts/python.exe scripts/migration/replay_current_python.py $replay
.venv/Scripts/python.exe scripts/migration/build_python_reference_deltas.py $replay --check
```

## 本轮核查细节

- 本地 PP-DocLayoutV3 运行 6 页，含论文、研报、财报、长表格和 small_ocr。示例7-研究报告第 2 页的 6 个双栏图题从普通正文恢复为各自图题，按检测框逐一核对。图题横向覆盖至少 80%，与唯一图表间距不超过 3 倍题高才转换。见本机 output/sync-real2.log。
- 真实页面上人为缩窄原生文字区域，论文模板第 2 页的 803 个采样点覆盖率由 7.8% 提高至 99.8%。研究报告首页仍为 42.7%，保留原结果。另一页采样不足。见 output/sync-coverage.log。此项只验证 PP 回退机制。
- XLSX 样例在 B2:F6 合并区域外增加 XFD1048576，验证未创建额外空单元格，部分区域只保留 2×3 跨度。Rust spreadsheet_projection 通过，xlsx_cells 和 xlsx_output 的旧 0.6.8 样例仍失败。用原工作簿核对 types (False, False) 的 6 个显示值，当前 Python 与 Rust 一致，包括小数、布尔、日期、时间、持续时间。相关显示格式在 1a8c3af 已调整。未覆盖旧预期。
- 本机从旧仓库恢复 GEOS 并校验，缺失样本使用独立解出的 0cef040 历史代码生成，目录 output/sync-reference-0cef040。build/migration 为本机忽略目录，非原始冻结集的逐字节副本。Form runtime 的 canonical 输入来自历史导出的普通 runtime，不能证明与原始 canonical 数据完全相同。Unicode 15 原件另存 legacy-native-groups-unicode15.json，使用 Unicode 16 重建 268 例并核对输入，Rust 同步负零旋转。FMA 测试改为核对奇异矩阵首像素行为，计时文件已存在时保留原件。密集页原请求缺失时用仓库内 20,198 字符 PDF 构造单区域请求。

- LynxTSR 修复三行及以上的 URL 路径续接，独立网址、显式空格和普通路径保持分隔。跨页单元格扫描遇到嵌套公式、图片、换行或代码时停止，避免跨对象误拼数字。OCR 原文仍按文本转义。
- 对照 MinerU `2a6d5621`，单个异常字符已能触发所属横排文本片段的批量识别。新增整批均有原文时的模型不可用回退，混合批次继续报错。尚未实现 Flash 的独立延迟渲染。
- 原生代码容器已有字符坐标投影，Python 走 `project_pdf_spatial_text`，Rust 走 `project_options`。新增同样的缺空格字形样例检查四空格缩进和空行。V4 实测 PDFium 会仅保留行首第一个空格。现对 algorithm 按首空格与正文间距恢复整数倍缩进，最多 64 格，不改普通正文。
- MinerU `a9b78062` 统一 V2 Torch 和 ONNX 的 Pillow Lanczos 缩放。RapidDoc 的 PP 预处理使用 OpenCV 三次插值，当前主测 V4，本轮保留现有缩放，待 V2 独立对照。

## 验证记录

| 日期 | 范围 | 结果 |
| --- | --- | --- |
| 2026-12-12 | Python 3.12，pytest 9.0.3，首批 12 个文件 | 169 通过，耗时 26.29 秒。使用系统 Python |
| 2026-12-12 | Rust 定向回归 | 10 通过，含代码缩进、局部 OCR、跨页表格、复合框和覆盖率 |
| 2026-12-12 | 同一批合成文件 | PDF 原文 ABC DEF 一致。普通 DOCX、Symbol F061 加编号 DOCX、含合并行的 XLSX 表格 HTML 一致。未覆盖扫描件 |
| 2026-12-12 | Rust 五包全量，新增代码投影测试前 | 203 通过、171 失败、4 忽略。167 项文件未找到，另缺 GEOS 源码包，2 项 FMA 断言失败，1 项 Unicode 上标差异。日志在本机 `output/sync-final.log` |
| 2026-12-12 | Python 22 个文件 | 357 通过，36.54 秒。见 output/sync-py-next.log |
| 2026-12-12 | Rust 图题归属、符号字体、像素、密集页和 XLSX 裁剪 | 定向通过。共享四页 symbol-post2.pdf 验证两端的字体处理 |
| 2026-12-12 | Python 本地 V3 实页 | 2 通过，11.02 秒。六图双栏归属及受控漏检回退 |
| 2026-12-12 | Rust 五包库测试复跑 | 373 通过、10 失败、4 忽略。单独的 Office 集成测试 1 通过、2 失败 |
| 2026-12-12 | Python 定向回归和本机 Rust 绑定 | Python 364 通过，另跑绑定配置 9 通过 |
| 2026-12-12 | Rust 五包库测试最新复跑 | 378 通过、8 失败、4 忽略。失败涉及表格 5 项、字体 2 项、公式标记 1 项。Office 集成测试另计 |
| 2026-12-12 | 五包复跑后新增的代码缩进测试 | Rust 单测 1 通过。重新编译绑定后，双端 V4 实测的五行代码中间结果和 Markdown 均保留 4 格、8 格缩进 |
| 2026-12-12 | 当前表格间距与连续跨页 | 新增共享样本 native-table-spacing.json，覆盖旧版首次差异的引擎、单元格、样式和表格块。Rust 定向 1 通过，Python 间距与续表 19 通过（含既有测试）。旧断言保留 |
| 2026-12-12 | PP V4 表内公式 | 开启公式模型后，两端 3 个公式的 HTML 相同。两个平方项正确，d = vt 中的 v 均误识为希腊字母 ν |
| 2026-12-12 | Python merge_table 单进程合成压力测试 | 250 页共 5000 行，逐行校验编号通过。提前移除已合并页缓存，峰值工作集从 71.5 降至 57.8 MiB，单次耗时从 13.37 增至 17.45 秒。仅测合并阶段，未证明提速 |
| 2026-12-12 | 长表优化后复跑 | 同一 250 页 5000 行输入，复用列数相同且无跨边界占位、无单元格拼接的行指标。单次 6.13 秒，峰值工作集 57.5 MiB，行号顺序全部正确。新增跨行表头与占位复算对照 |
| 2026-12-12 | XLSX 大合并区域 | Python 独立进程 A1:CV1000 成功，初始工作集 62.4 MiB、峰值 135.3 MiB。A1:CV1001 在展开前被拒绝，峰值 62.5 MiB |
| 2026-12-12 | 当前 Python 24 个文件 | 370 通过，含 PP V4 和跨页续表 |
| 2026-12-12 | 新编译 Rust 绑定 | 本地 debug 构建成功，使用 output/sync-binding 独立复测配置 9 通过，未替换已安装的包 |
| 2026-12-12 | 最新 Rust 五包库回归 | 主库 302、核心 3、推理 37、Office 17、PDF 30，合计 389 通过，0 失败，4 忽略 |
| 2026-12-12 | 最新 Rust 集成 | 表格投影、XLSX 单元格、输出、兼容、资源和 Office 图表共 6 通过，PDF 符号和渲染 2 通过 |
| 2026-12-12 | [OmniDocBench V4](../../evaluation/omnidocbench/README.md) | Rust **93.362**，1,651 页无失败，CUDA 解析 2,636.6 秒 |

从仓库根目录用 PowerShell 重跑回归。

```powershell
python -m pytest -q tests/test_composite_tables.py tests/test_sparse_pdf_repair.py `
  tests/test_lynxtsr.py tests/test_table_merge_continuation.py `
  tests/test_native_pdf_integration.py tests/test_pdf_pagination.py `
  tests/native_office/test_chart_bounds.py tests/native_office/test_doc_symbols.py `
  tests/native_office/test_docx_special_char_tables.py tests/native_office/test_symbol_fonts.py `
  tests/native_office/test_xlsx_package_normalizer.py tests/native_office/test_upstream_068_xlsx_images.py `
  tests/test_annotation_ownership.py tests/test_adaptive_pdf_render.py `
  tests/native_pdf/test_symbol_truetype.py tests/native_pdf/test_upstream_0612_unicode.py `
  tests/test_layout_recovery_priority.py tests/native_pdf/test_caption_grid_merge.py `
  tests/native_pdf/test_leading_flow_order.py tests/test_native_table_rotation.py `
  tests/test_native_table_spacing.py tests/test_native_table_spacing_parity.py tests/test_table_formula_orientation.py

$env:RAPIDDOC_TEST_V4_MODEL = (Resolve-Path 'D:/CodeProjects/doc/RapidAI/models/pp_doclayoutv4.onnx').Path
python -m pytest -q tests/verify_pp_annotation_corpus.py
cargo test -p rapiddoc-pdf --test symbol_glyphs --test render_pixels
cargo test -p rapiddoc-office --no-fail-fast --test spreadsheet_projection --test xlsx_cells --test xlsx_output --test xlsx_compat --test xlsx_resources --test office_charts

cargo test --lib -p rapiddoc -p rapiddoc-inference --no-fail-fast -- native_code_projection cell_boundaries nested_objects cross_page_cell coverage composite sparse_unicode_repair
cargo test --lib --no-fail-fast -p rapiddoc-core -p rapiddoc-pdf -p rapiddoc-office -p rapiddoc-inference -p rapiddoc
```

每轮结束时更新日期、代码状态、验证结果和首项待办。切换会话时可直接发送下面这句话。

> 阅读 docs/plans/upstream-sync.md，核对当前 Git 状态和未跟踪文件，从首个未完成事项继续，结束后更新本文档。最终统一评测由我执行。
