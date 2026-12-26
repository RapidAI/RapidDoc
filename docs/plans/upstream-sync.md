# RapidDoc 上游同步与开发进度

## 2026-12-26 OmniDocBench v1.6 双端全量评测、2 项精准修复与 12-26 上游同步

1. **OmniDocBench 评测发现并修复的 2 个双端 Bug**：
   - **V4 整页矫正防误矫强化**：`rapid_doc/model/layout/rapid_layout_self/model_handler/pp_doclayout/rectify.py` 与 `rust/rapiddoc-inference/src/layout/rectify.rs` 在 `_frame_homography` / `frame_homography` 端正版面检测中排除不规则插图/印章/行内公式框（`EXCLUDED_MODERATION_LABELS`），修复 `jiaocaineedrop_jiaocai_needrop_en_1175` 因大插图多边形拉高倾角导致的整页误矫（同时保留 `page-014dee5d` 等真实歪斜页的矫正提分）；同步在 `rust/rapiddoc/src/sdk/models.rs` 白名单支持 `layout_config["page_rectification"]`。
   - **公式 `\textcircled` 保留与 `\circled` 归一化**：`rapid_doc/model/formula/fix_utils.py` 与 `rust/rapiddoc-inference/src/formula/latex_repair.rs` 保留标准 LaTeX2e `\textcircled{...}`（避免将 `\textcircled{c}` 误转为 `⊙` 及 `pdflatex`/CDM 丢失 Unicode 圆圈字母），仅将非标准 `\circled{...}` 归一化为 `\textcircled{...}`。
2. **12-26 上游新提交同步（Python + Rust）**：
   - **MinerU `#5926`（`e4195d7d1` + `bb4860673`）压表红章分离与独立 OCR**：新增 `rapid_doc/backend/pipeline/seals.py` 并同步至 `batch_analyze.py`、`model_utils.py` 与 Rust `pipeline/seals.rs`、`processing/ocr/crops.rs`——印章不再污染表格 `layout_image_list`，压表红章 OCR 副本去灰黑底字，表格识别副本在无竞争红字时局部淡去浅红印色（原页图不变）。
   - **DocVortex `0.9.5`（`b9f5558` + `4527d67`）DOCX 拼音指南（`<w:ruby>`）展开**：`rapid_doc/_vendor/docvortex_core/analyzers/native/office/docx/package_normalizer.py` 与 `rust/rapiddoc-office/src/docx/normalize.rs` 将所有 `.xml` 部件（含 `word/` 外重定位与 UTF-16 BOM）中的 `<w:rubyBase>` 原文 run 提升保留。
3. **验证与 OmniDocBench v1.6 1,651 页全量结果（RTX 4090 独占，`max_workers=2`，全默认配置，`0` 失败）**：
   - 回归单测：Python `73 passed`（含 `tests/test_upstream_1226_fixes.py`）；Rust `guard_tests`、`ruby_tests`、`seal_table_tests`、`orientation::tests`、`formula` 全部通过，全语言 SDK 绑定（`python/c/java/node/cli`）编译通过。
   - **Rust**：总分 **`93.510`**（`93.5105`，文字 `0.04569` / CDM `95.053` / TEDS `90.047` / TEDS-S `95.027` / 阅读顺序 `0.12648`），耗时 **`1,038.80 s`**（对比 12-19 `93.509 / 1,304.78 s` 提速 **+25.6%** 且精度创新高）。
   - **Python**：总分 **`93.469`**（`93.4689`，文字 `0.04586` / CDM `95.053` / TEDS `89.940` / TEDS-S `95.027` / 阅读顺序 `0.12632`），耗时 **`1,278.26 s`**（对比 12-19 `93.468` 精度创新高，同配置下 Rust 比 Python 快 **23.1%**，双端 `1,554 / 1,651` 页逐字节一致）。

## 2026-12-26 Rust 原生规则表格零拷贝提速（零精度回退）

针对密集型原生 PDF 表格（如 `49－长表格-密集型.pdf`，单页 20,198 字符、130 线、139 矩形）上 Rust 原生规则表格曾因多层 `serde_json::Value` 深拷贝、`validate_tree` 与每单元格 JSON 往返耗时偏高（`1.15s–1.37s`，与纯 Python `1.34s` 接近）的问题，对内部路径完成 4 轮零拷贝重构，不改变任何公开 API / FFI 签名及 JSON 契约（`rapiddoc-python`、`rapiddoc-c`、`rapiddoc-java`、`rapiddoc-node`、`rapiddoc-cli` 均兼容通过）：

- **`pipeline/tables.rs`**：`page.facts.clone()` 改为按需惰性克隆，原生规则直接命中时完全跳过整页事实深拷贝。
- **`layout/native_adapter.rs` & `table/table_native_rule.rs`**：新增 `direction_parts`、`recover_table_region_borrowed`、`select_slice`，避免对 20k 字符/线/矩形整树重复打包与校验。
- **`table/table_native_text.rs` / `table_native_engine.rs` / `table_native_engine_policy.rs` / `table_native_candidate.rs` / `table_native_vector/*` / `table_native_aligned_numeric.rs` / `table_native_row_recovery.rs`**：全链路透传原生 `&Text` 与 `Vec<Glyph>`，消除跨阶段 `Glyph` JSON 序列化/反序列化、`validate_tree` 与 `validate_text` 重复遍历。
- **`table/table_text_styles/*` & `table_native_multiline/spatial.rs`**：新增按 `i64` 字符索引复用的 `SourceMap::Indexed`、`build_side_index`、`cell_roles_parts`、`recover_borrowed` 与 `tight_with_side`，单行单元格在 host 模式免深拷贝与重复合并。

**Release 实测对照与逐字节校验**：
- `49－长表格-密集型.pdf`（20,198 字符）：`table` 总耗时从 **`1.154s–1.372s` 降至 `0.533s`**（较优化前提速 **2.2x–2.6x**，较纯 Python `1.34s` 快 **~2.5x**）；其中 `table_native_recovery` 从 **`0.891s` 降至 `0.316s`**（`engine=0.076s`，`render=0.217s`）；`markdown` 与 `middle_json` SHA256 与优化前 **100% 逐字节一致**。
- `demo/pdfs/示例1-论文模板.pdf`（14 页）：`table_native_recovery` 从 **`10.8ms` 降至 `3.0ms`**（提速 **3.6x**），`table` 总耗时从 `28.7ms` 降至 `20.3ms`，`markdown` 与 `middle_json` SHA256 **100% 逐字节一致**。

## 2026-12-25 批次 3（P2 精简高 ROI 版）增量同步

对照上游 DocVortex `56b9f56`/`158c167`/`fe2f406` 与 MinerU `6c6e5001a`/`08ccc09eb`/`0183524c1`/`167782cc2`，完成精选高 ROI 项的 Python + Rust 同步与回归验证（经评估暂不切换 `onnxruntime-windowsml` 依赖、不引入 Torch+VLM 专属的多窗双槽 GPU 调度）：

| 项目及上游提交 | Python 与 Rust 同步范围 | 验证结果 |
| --- | --- | --- |
| Magika 未知 64 KiB JPEG 头兜底 · DocVortex `56b9f56` | Python `rapid_doc/utils/guess_suffix_or_lang.py`（`_has_jpeg_header` 复用 64 KiB 头部探测，保留 PDF/OOXML/OLE2 优先级）；Rust `rust/rapiddoc-pdf/src/pagination/single_image.rs` 新增 `has_jpeg_header` | Python `test_p2_1_*` 与 Rust `p2_1_and_2_*` 均通过，损坏 JPEG 魔数保持 `unknown` |
| 超大基线 JPEG `draft()` 预算内解码 · DocVortex `158c167` | Python `rapid_doc/_pagination_image.py` 新增 `is_baseline_jpeg`、`jpeg_draft_divisor`、`normalized_image_with_meta`（支持 1/2、1/4、1/8 IDCT 降采样并保留 EXIF 转正后原始比例，超 `max_source_pixels` 拒绝）；Rust `rust/rapiddoc-pdf/src/pagination/single_image.rs` 新增 `is_baseline_jpeg`、`jpeg_draft_divisor`、`decode_jpeg_rgb_within_budget`（基于 `turbojpeg::ScalingFactor`） | Python 与 Rust 均验证超预算基线 JPEG 自动 1/2 降采样并保留原始宽高与 EXIF 比例，渐进式 JPEG 与超上限输入处理正确 |
| 宽图折页横向分页 · DocVortex `fe2f406` + MinerU `6c6e5001a`（#5894） | Python 新增 `rapid_doc/_pagination_wide_folds.py`（`find_wide_folds`），联动 `_pagination_image.py`（`write_image_x_page` 写入 `/DocVortexFoldPanel 1`）与 `pdf_pagination.py`（`prepare_image_pdf` 水平折面切分、`prepare_long_page_pdf` 跳过已折页）；Rust 新增 `rust/rapiddoc-pdf/src/pagination/wide_folds.rs`（与 Python 逐项对齐）并在 `pagination.rs` 跳过 `/DocVortexFoldPanel 1` | Python 与 Rust 均验证三折页准确拆分、跨折横线拦截、上下两排拼版拦截及折页 PDF 不被二次纵向切分 |
| OCR 识别批张量预分配 · MinerU `08ccc09eb`（精简版） | Python `rapid_doc/model/common/image.py` 新增 `resize_ocr_batch`（单次预分配零填充 `(B, C, H, W)` 张量并原地写入），`rapid_doc/model/ocr/recognition_batch.py` 在标准 `TextRecognizer` 路径启用 | 与单行 `resize_ocr_line` + `np.stack` 逐位一致，`test_ocr_recognition_batch.py` 全部通过 |
| DirectML / macOS WebGPU ORT 告警过滤 · MinerU `0183524c1`/`167782cc2` | Python `rapid_doc/backend/ort_runtime.py`：Windows DirectML 会话创建前设 `ort.set_default_logger_severity(3)`；macOS WebGPU 插件首次注册期间精准过滤 `MATStreamingSessionDelegate` 重名日志并保留其他诊断 | `test_p2_5_*`、`test_ort_runtime.py`、`test_ort_calibration.py` 全部通过 |

**批次 1–3 总回归结果**：
- Python：`tests/test_upstream_p0_sync.py` + `p1` + `p2` + 题注/续表/公式/Office（**146 passed**）与既有分页/OCR/ORT 套件（**125 passed**），合计 **271 passed, 0 failed**。
- Rust：`rapiddoc-pdf`（`upstream_p2_sync` 2 passed）+ `rapiddoc-inference`（10 passed）+ `rapiddoc`（13 passed）+ `rapiddoc-office`（21 passed），合计 **46 passed, 0 failed**。

## 2026-12-25 批次 2（P1）增量同步

对照上游 MinerU `2e7e35bfb`/`b32d047f7`/`a98af58a7`/`af970460b`、`389cf7a5c`、`207485626`/`9a8f2692b`/`5ecbcb97d`，完成第二批 P1 精度与稳定性改进的 Python + Rust 双端同步与回归验证：

| 项目及上游提交 | Python 与 Rust 同步范围 | 验证结果 |
| --- | --- | --- |
| 公式解码期循环早停 · MinerU `2e7e35bfb`/`b32d047f7`/`a98af58a7`/`af970460b` | `rapid_doc/model/formula/fix_utils.py`（`REPEAT_HISTORY`、`is_quad_spacing_loop`、`has_repeating_tail`）+ `rapidformula_cuda.py`（`_stop` 接入 256-token 检查点与词表反映射）；Rust `rust/rapiddoc-inference/src/formula/repetition.rs`（`has_repeating_tail`、`is_quad_spacing_loop`、`should_stop_early`）+ `rapidformula.rs`（`Gpu::decode`），兼顾短周期守卫、未闭合 `\begin{` 累积、词表坍缩 8-gram、长周期（33..191）、交替块复读以及矩阵 `&` 保护 | Python `test_p1_1_*` 与 Rust `p1_1_*` 双端全部通过 |
| OCR 空正文块复用概率图轮廓补检 · MinerU `389cf7a5c` | `rapid_doc/model/ocr/runtime/ch_ppocr_det/utils.py`（`DBPostProcess.rescore_empty`）、`rapid_ocr.py`（`det_batch_predict` / `_batch_process_same_size`）、`analyze_utils.py`（仅对未遮罩纯正文块开启补检，补检行独立批次识别）；Rust `rust/rapiddoc-inference/src/ocr/detection.rs`（`score_slow`、`rescore_empty`、`boxes_with_rescore`）、`lib.rs`（`detect_body_regions_with_rescore`）、`rust/rapiddoc/src/pipeline/{mod.rs,ocr.rs}` | Python 与 Rust 均验证弯折/L 形轮廓在快速框评分漏检时由同张概率图精确轮廓重评分 100% 召回，且不干扰原批次识别 |
| PP-DocLayoutV4 整页透视/倾斜/剪切矫正与四角点直接投影 · MinerU `207485626`/`9a8f2692b`/`5ecbcb97d` | Python 新增 `rapid_doc/model/layout/rapid_layout_self/model_handler/pp_doclayout/rectify.py`，联动 `v4.py`（`decode_v4_projected`）、`main.py`、`typings.py`、`rapid_layout.py`、`batch_analyze.py`、`rapid_formula_pdf.py`、`page_orientation.py`、`model_json_to_middle_json.py`；Rust 新增纯 Rust 无 OpenCV 双线性采样模块 `rust/rapiddoc-inference/src/layout/rectify.rs`，联动 `v4.rs`（`decode_with_rectification`）、`lib.rs`、`rust/rapiddoc/src/pipeline/{orientation.rs,mod.rs}`、`sdk/config.rs`；与 MinerU 对齐在 V4 OCR 页默认开启（可通过 `layout_config["page_rectification"]=False` 或 `RAPIDDOC_PAGE_RECTIFICATION=false` 关闭，不触发非 V4 的外部方向模型）；含端正版面误歪拦截、剪切竖边复核、透视强度缓和、四角点直接投影与直角旋转无损回退 | Python + Rust 默认开关、配置关闭、几何校验与单应逆映射回归全部通过 |

## 2026-12-25 批次 1（P0）增量同步

对照上游 DocVortex `642dbf7..d1d9ffd`（0.9.0–0.9.2+）与 MinerU `f19a723f3..483d56211`（4.5.0–4.5.2+），完成第一批 P0 纯算法修复的 Python + Rust 双端同步与回归验证：

| 项目及上游提交 | Python 与 Rust 同步范围 | 验证结果 |
| --- | --- | --- |
| 原生 PDF span 边界单引号/反引号 · MinerU `6480a21ba` | `rapid_doc/utils/span_pre_proc.py`（`LINE_STOP_FLAG`/`LINE_START_FLAG`）与 `rust/rapiddoc/src/page_assembly/native_text.rs`（`STOP`/`START`）补齐 `'`, `’`, `` ` `` 与 `‘` | `tests/test_upstream_p0_sync.py` 与 Rust `span_edge_keeps_single_quotes_and_backtick` 双端通过 |
| 压表印章不阻断续表与题注/脚注 · DocVortex `d1d9ffd` | `rapid_doc/utils/table_merge.py`、`rust/rapiddoc/src/legacy_table_merge.rs` 支持跳过与页边界表格相交的印章并保留阅读顺序；`pipeline_magic_model.py` 与 `rust/rapiddoc/src/page_assembly/magic.rs` 在题注/脚注归属中排除压表印章（仅贴边或分离印章仍阻断） | 双端合并与归属单测通过（覆盖压表放行、贴边阻断、压表印章不抢表题/表注） |
| 公式 LaTeX 后处理与修复升级 · MinerU `7b3b51b32`..`c4e5bfdd7`（12 个提交） | `rapid_doc/model/formula/fix_utils.py`、`pp_formulanet_plus/post_process.py` 与 Rust `rust/rapiddoc-inference/src/formula/latex_repair.rs`、`formula/mod.rs`、`ocr/unicode_fix.rs`：栈匹配嵌套环境由内向外闭合、`\up*` 白名单防误杀、`\Bar`→`\bar` 与 MathJax/KaTeX 符号便携化（含 `\textcircled` Unicode）、跨 `&` 分列定界符降级、重复脚标与 `\\` 后方括号保护、对齐花括号与缺参修复、保留弯引号的幂等 ftfy | Python + Rust 全部 41 组修复与保留用例及幂等性通过，`production_resources` 资源预算测试通过 |
| 连续表格表题（含单位行）与脚注归属 · DocVortex `1c7593c`（#5909） | Office 侧（`office_magic_model.py`、`magic_model_utils.py` 与 `rust/rapiddoc-office/src/document_output/mod.rs`）支持连续表格上下表题方向推断、表题+单位行提升、正文引用过滤及链式决胜；PDF 侧（`pipeline_magic_model.py`、`magic_model_utils.py` 与 `rust/rapiddoc/src/page_assembly/magic.rs`）支持堆叠表题簇联合外框距离与纵向邻表决胜 | Python + Rust Office/PDF 连续表格测试通过，`rapiddoc-office` `doc_stories`/`doc_body`/`docx_header_footer` 全部通过 |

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

每轮同步后记录上游版本、采用的改动、验证结果和待办事项。
