# RapidDoc 浏览器绑定（开发中）

本目录使用独立 Cargo workspace 与私有 npm 包。根工程不需要浏览器工具。运行前先阅读[架构设计](../../docs/wasm/architecture.md)和[任务状态](../../docs/wasm/roadmap.md)。目前支持 Windows x64 构建机，浏览器验收基线为 Chrome。

## 环境与可复现输入

在本目录使用 Python 3.12、Node 24、Rust 1.98.1 MSVC、Visual Studio C++ 工具和 Git。安装 Rust 的 wasm32-unknown-unknown 与 wasm32-unknown-emscripten 目标。将 Emscripten 7.0.5 的 Windows x64 SDK 激活到当前终端。Emscripten、wasm-bindgen CLI、CMake 和 Ninja 的发布来源、版本及摘要见 [versions.json](build/versions.json)。从归档安装时先核对 sha256。Rust、CMake、Ninja 的摘要对应实际可执行文件。CLI 和 Emscripten 同时记录归档与可执行文件摘要。

在独立的浏览器构建终端执行以下操作，避免将 Web 工具链设成全局变量。

```powershell
rustup target add wasm32-unknown-unknown wasm32-unknown-emscripten
python -m pip install --target target/tools-py cmake==3.31.10 ninja==1.13.2
$env:PATH="$PWD/target/tools-py/cmake/data/bin;$PWD/target/tools-py/bin;$env:PATH"
npm ci --ignore-scripts
python build/bindgen.py
python build/tools.py
python build/prepare.py
npm run build
```

也可给 bindgen.py 传入已下载的 CLI 压缩包。支持通过 RAPIDDOC_WASM_TOOLS 指向已有 SDK 缓存（emconfig、install/emscripten、tools/cmake/data/bin、tools/bin）。不在仓库记录绝对路径。原生基线使用独立终端，Visual Studio 2026 需要新版 CMake，本机验证用 4.5.1。

工具校验同时比对 npm 中的 ORT Web、PDFium 二进制，以及原生 models.json 中的检测、识别、版面和扩展模型。模型以内容摘要锁定，默认不下载、不打包。npm 包许可不替代 PDFium 等内含组件的第三方许可。模型来源和再分发要求在正式发布前按具体权重另核。

## 构建边界

- 先运行 prepare.py 再直接执行 Cargo。脚本读取根锁文件和已校验的上游归档，在本目录生成 clipper-sys 的独立构建副本与 TurboJPEG 源码。仅在 build.rs 为 Emscripten 增加平台分支，校验补丁后的完整文件摘要。上游算法文件保持原字节。根锁文件与 Cargo 缓存只读。
- browser.py 使用本目录的锁文件、target 和 dist。Web 和 PDF 目标使用 wasm-bindgen。Office 和 OCR 目标采用 Emscripten、C++ 异常、8 MiB 栈、可增长内存和静态 TurboJPEG，关闭本机 SIMD，longjmp 使用 WASM。完整参数见 [browser.py](build/browser.py)。开发和 Release 构建使用独立目录。
- npm run check:native 比对基准提交的根成员、发布输入和 8 份目标特性树摘要。完整树保存在 target/native-inputs。仅在独立复核原生变更后使用 python build/native_inputs.py --record 更新快照。此检查不上传、不打标签，不能替代六平台原生构建。

## 使用及验收

将整个 dist 目录按原相对路径托管，使用 ESM 入口。浏览器须能加载同源模块 Worker，静态服务器需为 .wasm 返回 application/wasm。不要直接双击 HTML 文件。Office 入口支持 DOC、XLS、PPT、DOCX、XLSX、PPTX。

```js
import { createEngine } from "./dist/index.js";

const engine = createEngine();
try {
  const result = await engine.parse(file, { signal: controller.signal });
  preview.textContent = result.markdown;
  // 对于 images/example.png，读取 result.assets.get("example.png")。
} finally {
  engine.dispose();
}
```

file 可为 File 或 Uint8Array。controller 是调用方创建的 AbortController。连续解析时复用引擎，在最后一次任务完成后释放。取消正在执行的任务会终止专属 Worker；下一项自动新建。文件内容和附件只在本地处理。空输入遵循原生 Office 默认策略，返回空文档。测试页只下载 Markdown，引用图片由 SDK 单独返回。

| 命令 | 作用 |
| --- | --- |
| npm test | 使用已构建的 dist。Chrome 只允许本机回环地址，逐字段对比原生基准、附件、取消和错误恢复 |
| npm run test:package | 将本地 tgz 离线安装至独立目录，使用安装后的静态文件重复测试，覆盖选文件、预览和导出 |
| python tests/baseline.py | 在原生终端对照 6 份样例。使用 tests/reference 下独立的原生锁文件及未打补丁的 rapiddoc-office |
| npm run check:native | 校验原生工作区成员、发布输入和 CPU／CUDA 特性树 |

tests/baseline.py --record 仅用于复核原生变更后更新预期值。禁止用浏览器输出覆盖基准。tests/site/index.html 可复制到临时站点的 dist 文件旁，使用 HTTP 静态服务预览。验证页支持 Office、图片 OCR 和实验性 PDF 按页导出。生产网站暂未接入。

## 图片 OCR（M3）

将 [versions.json](build/versions.json) 中的 PP-OCRv6_det_small.onnx 和 PP-OCRv6_rec_small.onnx 放在部署站点的 models/，或向 createEngine 传入 modelBaseUrl 指定模型目录。使用 HTTPS 或 localhost，静态服务需为 .mjs 返回 JavaScript 类型，为 .wasm 返回 application/wasm。模型单独部署，文件名与 SHA-256 必须匹配。使用独立站点目录，打包前不要把权重放进 npm 的 dist 目录。跨域模型服务需要允许站点读取响应。

```js
import { createEngine, clearModelCache } from "./index.js";
const engine = createEngine({ modelBaseUrl: "/models/" });
try {
  const doc = await engine.parse(file, { onProgress: console.log });
  console.log(doc.markdown, doc.content_list_json, doc.metadata.timings);
} finally {
  engine.dispose();
}
// 仅在用户要求清除持久缓存时调用 await clearModelCache()
```

PNG、JPEG 通过文件头识别。识别结果逐行返回 text、points、confidence 和 detection_score。timings 单位为毫秒，download 包括缓存读取和摘要校验，initialize 计模型会话创建，preprocess 计解码和检测输入准备，inference 累计各次推理，postprocess 包含裁剪、识别组批和解码。首次 Worker 和 WASM 加载另计。清除缓存不会销毁活动会话。缓存不可用时仍可在线运行。

在本目录执行以下回归。测试脚本读取本地模型，不访问远程模型服务。

```powershell
npm test
$env:RAPIDDOC_MODELS = (Resolve-Path target/models).Path
npm run test:ocr
python tests/features.py
npm run test:package
```

[test:ocr](tests/ocr.mjs) 对照 [原生基准](tests/ocr/reference.json)。如需重建，先执行 cargo build --locked --manifest-path tests/ocr-reference/Cargo.toml，再用已安装 Pillow 的 Python 执行 python tests/ocr_inputs.py "$env:RAPIDDOC_MODELS" "原生 onnxruntime.dll 的完整路径"。人工复核 target/ocr 后再更新 tests/ocr，避免自动覆盖基准。

## OCR、公式和表格 WebGPU

默认使用 WASM。可给 `createEngine`、`parsePdfPages`、`createImageAnalyzer` 或 `analyzeImage` 传入 `webgpu`，其值为站点托管的同版本 ORT asyncify WASM 的 gzip 二进制 URL，目录内需有匹配的 `ort.webgpu.min.mjs` 和 `ort-wasm-simd-threaded.asyncify.mjs`。仅使用受信任的运行库地址。检测和识别分别建立会话，GPU 初始化或执行失败时该角色改用 WASM。图片结果的 `metadata.timings.providers` 记录最终会话后端。同一 Worker 内的版面和 OCR WebGPU 调用需串行执行。

GPU 文字识别只合并填充宽度相同的批次。识别模型追加 ArgMax 和 ReduceMax 算子，每个时间步回传字符编号与分数，Rust 调用共享的 `ctc::decode_compact`。公式模型按交叉注意力特征拆分，WebGPU 编码，WASM 循环解码。表格模型把网格计算的 double 常量和转换改成 float32，分割与单元格分类均请求 WebGPU。区域模型的 `onProgress` 在推理完成时报告 `provider`，具体算子可能由 ORT 回退到 CPU。

`src/gpu-graphs.ts` 只针对已校验的模型生成。更新权重后，在 `target/models` 准备区域模型并将 `RAPIDDOC_MODELS` 指向 OCR 权重目录，使用安装了 onnx 和 numpy 的 Python 运行 `python build/gpu_graphs.py`，核对分割边界和张量形状。运行 `npm run test:gpu-regions` 对照 WASM、GPU 运行库缺失、可用 GPU 三种路径。

## PDF 和 PP-DocLayoutV4（M4，实验性）

官网 Worker 与 SDK 的 `parsePdfPages` 共用 `pdf.mjs` 的 `open` 和 `parsePage`。每个 Worker 将 PDF 字节交给 Rust 的 `PdfDocument` 一次，在 finally 中调用 `close()`。文档对象持有输入字节、分类结果及当前 Worker 独占的 PDFium 文档句柄。渲染、分类、文字和表格几何读取复用句柄，页和位图仍逐次释放。Rust 异步入口负责区域任务选择和缺字回退。模型推理由浏览器异步执行。文字页复用 `PdfSource`、DocVortex 表格规则和原生表格分词。SDK 默认只使用 PDF 表格规则。传入 `regions` 后仅启用指定项，区域模型按需下载。表格优先使用 PDF 规则，未命中时使用原生分词或页面 OCR，必要时补做区域 OCR 并复用网格。公式按区域回填，单项失败保留其他结果。印章检测后 SDK 使用区域 OCR，官网可提供曲线矫正后的文字。浏览器没有原生的第二套表格模型。

完整构建使用仓库自带的 GEOS 3.13.1 源码归档，首次编译需等待 CMake 构建静态库。PDFium 和版面分析模块按需加载。将 dist 原样复制到测试站点，再把 [模型清单](build/versions.json) 中的 pp_doclayoutv4.onnx（134,076,426 字节）和 M3 两份 OCR 模型放在站点 models/。使用 HTTPS 或 localhost。手动验证时将 tests/site/index.html 放到站点 index.js 同级。

```js
import { parsePdfPages } from "./index.js";

for await (const page of parsePdfPages(file, {
  // Optional. Omit to avoid additional model downloads.
  regions: { table: true, formula: true, seal: true },
  first: 0,
  last: 1,
  modelBaseUrl: "/models/",
  onProgress: console.log,
})) {
  const { markdown, middle_json, content_list_json, assets } = page.document;
  console.log(page.index, page.method, page.layout.regions, markdown);
}
```

- 输入为 File 或 Uint8Array。first 从 0 起，last 为不含在内的结束页，省略时到文档末尾。传 signal 可取消。退出循环会销毁本次专属 Worker。
- 默认逐页返回，不收集全文。若需要跨页合并，传入可选的同步回调 `onDocument: doc => console.log(doc.markdown)`。完整遍历后调用一次，提前退出、取消或解析失败时不调用。启用后 Worker 会保留所选范围的中间结构直至收尾。返回的 markdown、middle_json、content_list_json 按选区从 0 编页，逐页结果保留源页号。附件仍从各页的 assets 保存，回调不重复传输 PNG。
- 分类作用于选中页范围，按照原生策略选择 txt 或 ocr。混合文档整段可能使用 OCR。layout.regions 的坐标基于渲染图像宽高。assets 是按名称索引 PNG 字节的 Map。验证页只下载 Markdown，调用方可用 SDK 保存附件。
- 限制为 64,000,000 字节输入、单页 16,000,000 像素。加密或损坏文档拒绝解析。PDF 标记的旋转由 PDFium 处理。需要额外模型旋转的页面会明确报错。原生文字不足且组装要求补识别时，仅当前页回退整页 OCR。未验证任意非嵌入字体、复杂表格、公式及跨页段落恢复。缺少 Magika 时保留原生 txt 回退。该入口与 createEngine().parse 的 Office 和图片路径分离。

在 bindings/wasm 执行以下命令，模型路径指本地文件。测试服务器只监听回环地址。

```powershell
$env:RAPIDDOC_MODELS = (Resolve-Path target/models).Path
$env:RAPIDDOC_LAYOUT = (Resolve-Path target/models/pp_doclayoutv4.onnx).Path
npm run test:pdf
npm run test:pages
npm run test:layout
npm run test:export
```

PDF 基准由 tests/pdf-reference 的原生程序生成，参数依次为原生 PDFium 动态库、各非加密样本路径。tests/pdf_inputs.py 使用 PyMuPDF 生成样本。版面基准使用 tests/ocr-reference 的 layout 二进制，参数为原生 ORT、版面权重、GEOS C DLL 和 tests/layout/columns.png。OCR 基准使用同工程的 ocr-reference 二进制，参数为原生 ORT、模型目录和 tests/layout/columns.png，将标准输出保存为 target/layout-ocr.json。tests/export-reference 的程序接收该 JSON 路径和 GEOS C DLL，写入 target/columns-native.md。仅在主动重建基准时运行原生生成器，核对后再替换预期文件。常规浏览器测试不需要原生运行库。

## 独立交付与图片扩展（M5）

`rapiddoc-wasm@0.1.0-alpha.1` 为本地私有候选包。使用上面的构建环境，将 build/versions.json 中七份模型按 filename 放在 target/models，按 sha256 校验。普通构建不下载权重。独立 Windows CI 的 build/ci.py 会下载已锁定的 SDK、GEOS 和测试权重。

```powershell
python -m pip install packaging==25.0
cargo fetch --locked
npm run build:release
npm run test:release
npm run test:preview
$env:TEST_RELEASE = '1'
npm run test:extras
node tests/backends.mjs
node tests/release.mjs --self-test
python build/report.py
```

- Release 在 target/release-site/dist。test:release 对白名单打包，离线安装后检查声明、文件内容和 Office 样本。target/release-pack.json 指向本机归档。test:preview 使用 Git for Windows 的 OpenSSL，亦可设置 OPENSSL。证书仅用于回环 HTTPS。可用 Playwright CLI 安装 firefox、webkit 后分别运行 node tests/preview.mjs firefox、webkit 或 mobile。mobile 模拟 Pixel 7。
- 独立工作流仅做构建测试。手动候选校验要求当前提交、WASM_SOURCE 与 wasm-v0.1.0-alpha.1 标签一致，且工作区干净。没有上传步骤。仓库外发布前复核包名、模型分发条件及静态链接 GEOS 的许可和重新链接材料。
- 托管时将 dist 内文件放进同一版本目录，模型单独托管。跨域模型源需允许站点来源。首页无需预取模型。更新用新路径，保留旧目录可回滚。多线程探针需要 COOP same-origin 和 COEP require-corp。WebGPU 探针使用开发依赖中的额外运行时，可能部分回落 CPU。SDK 在支持 SharedArrayBuffer 和子 Worker 的跨源隔离 Worker 中使用逻辑核心数的三分之一（向下取整，最少 1、通常最多 4 线程。至少 20 个逻辑核心时，独立 OCR、区域模型和显式指定 dedicated 的单路版面上限为 6 线程），其余情况使用单线程 CPU。

```js
import { analyzeImage } from "./dist/index.js";
const table = await analyzeImage(pngFile, "table", {
  modelBaseUrl: "/models/",
  signal: controller.signal,
  onProgress: console.log,
});
console.log(table.tokens, table.cell_bboxes, table.logic_points);
```

每次调用一个专属 Worker，按需加载模型，可取消。输入上限 32,000,000 字节，PNG 解码另受原生像素预算限制。印章输入需 8 位 RGB。四项独立调用，不自动加入 PDF 流程。

| 任务 | 模型 | 结果 |
| --- | --- | --- |
| orientation | rapid_orientation | 旋转角度、分数、差值 |
| table | LynxTSR | 默认返回 HTML 结构标记、单元格坐标和行列范围，不自动执行 OCR |
| seal | pp_ocrv4_mobile_seal_det | 印章多边形和分数，不含印章文字 |
| formula | rapid_formula_m | 单张公式的 LaTeX 字符串数组，权重约 144 MB |

表格任务与 Rust 原生共用图像预处理、网格划分和合并单元格逻辑。模型目录需要提供 `lynxtsr_eyes_splitter.onnx` 和 `lynxtsr_head.onnx`，清单键分别为 `table` 和 `table_head`，独立校验和缓存。超过 2560 个网格时沿用原生策略，跳过合并模型。

若已有 PDF 文字或 OCR 结果，可在调用选项中传入 `tableTokens: [{ text, bbox }]`。坐标以表格裁图左上角为原点，单位为像素。Rust 负责文字归格、排序、规则网格的漏行恢复和 HTML 转义，额外返回 `values`、`html` 和表示文字覆盖是否充足的 `complete`。此接口处理单张表格裁图，不执行原生 PDF 的 DocVortex 规则解析。

迁移旧版时请移除对 `confidence` 的依赖。LynxTSR 不提供整表置信度。`cell_bboxes` 使用原图像素坐标 `[x0, y0, x1, y1]`，`logic_points` 使用从零开始的闭区间 `[起始行, 结束行, 起始列, 结束列]`，顺序与 HTML 单元格一致。

原生对照使用 tests/ocr-reference 中的 extras 二进制，工作目录为 bindings/wasm，传入原生 onnxruntime.dll 路径，输出 target/extras-native.json。核对后才能更新 tests/extras.json。每项目前各一个样本。真机测试须重新核对角度、表格标记和公式文本、印章顶点，分数误差小于 0.001，表格坐标误差小于 0.1 像素。另记录冷启动、再次加载、取消重试和大模型内存表现。
