# RapidDoc 浏览器版与 HZKitty 官网交接

**当前进展**：官网和浏览器 SDK 使用 Rust/WASM `PdfDocument`。原生 SDK 走 `pipeline::Engine`，两端尚未共用整条文档调度。文档按页渲染，区域推理期间按内存和页数限制预取版面；主线程仍保留预览。模型会话在页面内常驻。保留 PP-OCRv6 Small，默认尝试版面、OCR、表格和空闲时的公式编码 WebGPU，可在设置中关闭。没有启用 DocVortex 无模型整页解析。

最新调度与缓存行为见文末第四轮。前几轮的复用版面和双路 GPU 记录仅供历史对照。

## 1. 接手时先确认版本

| 对象 | 本次核对位置 | 特别注意 |
|---|---|---|
| RapidDoc | `D:\CodeProjects\doc\RapidAI\next\RapidDoc`，`codex/wasm`，`cd5bc99` | 浏览器源码在 `bindings/wasm`。`main` 的 `37dfeff` 已移除专属模块。切换前检查工作区，不要覆盖未提交内容 |
| HZKitty | `D:\CodeProjects\doc\RapidAI\next\hzkitty-web` | 独立 Git 仓库，有本地未提交改动。用当前工作树。勿重置或随意提交 |
| 本机 SDK | `hzkitty-web/.local-sdk/` | Git 忽略的本地快照，单独备份。仅克隆网站或运行 npm ci 无法恢复它 |
| 网站 | [项目页](https://hzkitty.com/rapiddoc/) · [文档解析](https://hzkitty.com/playground/) · [模型体验](https://hzkitty.com/models/) | 以下结论来自本地源码和资源，未确认线上部署的版本、响应头或控制台配置 |

移动到另一台机器时，带上本文、两份工作树（含官网未提交修改）、网站 `.local-sdk` 或可复现的 SDK 构建环境。做代码审查时只需源码、清单与脱敏的测试数据。不要把模型、私人文档、浏览器缓存、凭据或整个构建目录上传到公共仓库。

### 开发与发布使用同一份 SDK

`scripts/resources.mjs` 读取 `.local-sdk/target/release-pack.json`，校验 tgz 的 SHA-512，再按 `pack.dir/package.json` 的 files 清单加载运行文件。开发与生产均使用候选包，旧版覆盖参数已删。构建会检查 PDF WASM 导出，缺少 PdfDocument 的旧包需要重新打包。归档摘要不覆盖解包目录，更新时需要同步复制整个候选目录和清单。GPU 运行库来自 SDK 根目录下的 `node_modules/onnxruntime-web/dist`。

在官网目录运行以下只读检查，记录候选包路径和摘要。设置 `RAPIDDOC_WASM_DIR` 前后都应核对。开发和生产有差异时，记录原因再决定是否发布。

```powershell
Set-Location 'D:\CodeProjects\doc\RapidAI\next\hzkitty-web'
$inspect = @'
import {routes} from './scripts/resources.mjs';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
for (const key of ['/sdk/pdf/pdf.mjs','/sdk/pdf/rapiddoc_web_pdf_bg.wasm','/sdk/sessions.js','/sdk/ocr-engine.js','/sdk/extras-worker.mjs','/sdk/models.js']) {
  const file = routes.get(key);
  const bytes = readFileSync(file);
  console.log(key, createHash('sha256').update(bytes).digest('hex').slice(0,16), file);
  if (key.endsWith('pdf.mjs')) console.log('analyzePage',bytes.includes('analyzePage'),'finish_document',bytes.includes('finish_document'));
}
'@
node --input-type=module -e $inspect
```

## 2. 速度差异的证据和边界

对照 PaddleOCR.js 提交 `5cf9233` 的 [Demo](https://github.com/PaddlePaddle/PaddleOCR/blob/5cf92330404ea5860077b488557bdce2268e980e/paddleocr-js/apps/demo/src/main.ts)、[模型菜单](https://github.com/PaddlePaddle/PaddleOCR/blob/5cf92330404ea5860077b488557bdce2268e980e/paddleocr-js/apps/demo/index.html)、[运行时](https://github.com/PaddlePaddle/PaddleOCR/blob/5cf92330404ea5860077b488557bdce2268e980e/paddleocr-js/packages/core/src/runtime/ort.ts) 和 [识别批处理](https://github.com/PaddlePaddle/PaddleOCR/blob/5cf92330404ea5860077b488557bdce2268e980e/paddleocr-js/packages/core/src/models/rec.ts)。

- Paddle Demo 先 initialize，后续复用实例，单次 total 与初始化分开。auto 在适配器可用时优先尝试 WebGPU，建会话失败再尝试 WASM。默认菜单首项是 PP-OCRv5 Mobile。对测应手动选择 PP-OCRv6 Small，核验权重、输入、检测框数和后端。
- RapidDoc 在 `bindings/wasm/src/sessions.ts` 为 OCR 检测和识别分别选择后端。单模型正常完成后保留引擎，换图复用，换模型或离开页面释放。官网计时包含输入准备、下载确认、缓存读取、加载和绘制。
- 浏览器 Cache Storage 保存权重字节。Worker 中的 ORT 会话保存初始化状态，二者独立。冷启动、命中磁盘缓存后新建会话、复用热会话应分开统计。

### 已有探索实验

本机 Windows、无头 Chrome、22 个逻辑处理器，`hzkitty-web/samples/scores-page.png`，1368 × 1625，输出 40 行。原型仅在临时 HTTP 服务修改发给浏览器的 SDK 模块，未写回分支。CPU 和 GPU 对照使用同一套本地 PP-OCRv6 Small 权重、相同 Worker 和输入。GPU 试验换用 WebGPU 版 ORT 并指定 WebGPU EP。检测输入为 1 × 3 × 960 × 800，文字识别按宽度分组，共 10 批。

| 配置 | 新建引擎首次 | 复用第 2 次 | 复用第 3 次 |
|---|---:|---:|---:|
| WASM 6 线程 | 3.271 s | 3.971 s | 5.045 s |
| WebGPU | 7.383 s | 1.060 s | 1.064 s |

GPU 首次初始化约 2.27 s，首次推理约 4.24 s。第 3 次检测约 127 ms，识别约 706 ms，预处理 35 ms，后处理 194 ms。另一轮独立测试的 3 次热运行中位数为 WASM 单线程 6.80 s、多线程 3.97 s。不要把两轮的冷启动混在一起。

**结论限制**：热调用有约 4 倍提速的样本，首次调用更慢。未与 Paddle 进行同权重对跑，未核对逐字、置信度、GPU 算子分配或整篇 PDF 速度。行数相同不能证明识别结果一致。旧实验脚本在本机临时目录 `$env:TEMP\paddlejs-5cf9233`（timed.cjs、cpu.log、gpu.log、bench.log），可能被系统清除。脚本依赖旧的模型位置，复用前先检查路径和网络请求。

## 3. 哪些能力可以共用

下表网站路径以 `hzkitty-web/src/client` 为起点，SDK 路径以 `RapidDoc/bindings/wasm/src` 为起点。

| 功能 | 当前执行路径 | 建议 |
|---|---|---|
| 单图 OCR | `models.ts → recognition.ts → inference.ts → index.ts → worker.ts → ocr-engine.ts → sessions.ts` | 检测和识别分别试 GPU。优先复用会话，保留 WASM 回退 |
| 图片及扫描 PDF | `pipeline.ts → document-worker.ts`，`read ??= await openOcr(...)` | 同一 Worker 已在文档内复用。接入共用 OCR 后端后可受益。单独测整篇、双 Worker、显存峰值 |
| 文字 PDF | PDFium 渲染及文本层、版面、按需识别与导出 | 有文字层的页可能完全跳过 OCR。仅 OCR 加速对这类页面收益有限 |
| 版面 | 文档 Worker 已有 WebGPU 尝试、模型适配及 CPU 重试，空闲 Worker 在页面内保留。单模型 `layout-worker.ts` 另走默认路径 | 可共用后端选择逻辑，勿把当前版面专用模型变换套给其他权重 |
| 表格 | 文字 PDF 路径先尝试 DocVortex；模型路径走 `extras-worker.mjs` 的 LynxTSR 双模型，可能需要文字 OCR | 规则路径无 GPU 推理需求。两模型单独测，保留当前禁用图优化设置作为基线，核对 HTML 行列、合并单元格和文字 |
| 公式 | extras 中单独推理，读取 int64 输出 | 验证动态尺寸、数据类型、算子覆盖及 LaTeX 正确性后决定是否启用 |
| 印章、方向 | extras 推理，印章文字还可能用 OCR | 小模型先测启动及传输代价，印章检测和文字识别分计 |
| Office | `workbench.ts → createEngine → worker.ts → bridge.ts` | 原生结构转换通常无需 OCR。WebGPU 无法加速普通 Office 结构解析 |

`parsePdfPages` 的 SDK Worker 在 `pages.mjs`，官网另有 `document-worker.ts`。两条路径都要测。`extras-worker.mjs` 当前只缓存在用任务，切换任务会释放之前的会话。文档并行时不要让每个 Worker 都常驻所有模型。

## 4. Rust 重构取舍及实现顺序

**当前建议**：官网体验以性能为目标，保留现有 Rust 算法和浏览器运行时边界。先改浏览器 SDK 与 Worker 生命周期。原生 SDK 不改接口，暂不把整套同步 `RapidDoc::parse_bytes()` 移植到浏览器。WebGPU 不会自动消除算法差异。

1. **先量清楚。** 在每个任务记录输入尺寸、模型哈希、检测框数、识别批次及宽度、实际线程设置、请求的 EP、会话创建及推理失败原因。分开记录下载确认等待、取模型与校验、初始化、预处理、det、rec、后处理、绘制、导出和总耗时。避免输出用户文档正文。
2. **验证常驻复用。** 单图任务的 AbortSignal 只管理当前请求，正常完成后保留会话，无空闲超时。文档页按单路或双路复用 Worker。每份文档处理结束后释放 Rust 文档对象，关闭页面释放引擎。
3. **再引入可选后端。** 同一 SDK 内统一运行库 URL、会话创建、出错重试和释放；按角色与模型哈希选择后端。优先试 det、rec，分别允许 WASM。显式传 `executionProviders: ["webgpu"]`，创建或运行失败后释放故障会话，以 `["wasm"]` 重新创建并对同一输入重试一次。取消、资源上限和模型校验失败不触发后端重试。保留 CPU 手动开关，显式区分请求、成功路径和降级，单个算子实际分配需 profiling。避免把版面 GPU 标签当成整个文档的后端。
4. **再评估其他模型。** 注意网站 `scripts/stage.mjs` 目前给网站 Worker 注入 GPU 二进制 URL，预编译的 SDK Worker 不会自动拿到它。要给 SDK 明确传递运行库资源地址和解压逻辑，保持 ORT JS、WASM 与模型版本匹配。不要只改 EP 字符串。识别输出目前整块复制到 Rust WASM 堆，先测数据搬运后再考虑优化。参考 [ORT WebGPU](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html) 和 [环境配置](https://onnxruntime.ai/docs/tutorials/web/env-flags-and-session-options.html)。
5. **把解析一致性单独决策。** `rust/rapiddoc/src/lib.rs` 在 wasm32 下仍排除了原生 sdk 和 pipeline。已复用 `pdf_source.rs`、`document_output.rs`、部分 DocVortex 表格和跨页处理。整页 DocVortex 规则路径、原生推理调度及所有回退策略尚未统一。若目标变成与原生逐页一致、必须复用新算法或长期维护两个调度器代价明显，再评估共享 Rust 流程与异步宿主接口。先做一份有文字层和扫描页的混合 PDF 原型，验证取消、内存、失败重试和原生性能。不要在网站追加一套 Rust 已有的解析算法。

### 复测清单

- 相同机器、浏览器、电源状态、权重和输入。在 Paddle 与 RapidDoc 分别测强制 CPU、GPU、自动选择。确认两边都能用相同权重时再做等价对比。核对检测缩放和阈值，RapidDoc 检测长边上限 960，框阈值 0.5，unclip 1.6；Paddle Demo 的框阈值和扩框参数可调。
- 每组单独记录首次、缓存命中新建会话、复用会话。建议热身后至少 10 次，报告中位数、范围、失败率和峰值内存。用内置正确答案或人工校对比较文本、漏行、框坐标、HTML、公式和导出，禁止只看速度。
- 图片用 scores-page.png、细字长行和拍照件。文档用 `demo/pdfs/示例1-论文模板.pdf` 第 8 页，验收含表头 3 行 4 列，数据行分别为 10/200/40 和 233/40/80；同时测全 14 页、纯扫描、混合 PDF、跨页表格与 Office。比较预览、下载的 Markdown、JSON 和图片引用。
- 补测无 GPU、隔离头缺失、模型缓存损坏、首次拒绝、取消重试、长时间空闲后再开和显存不足。记录 `crossOriginIsolated`、`navigator.hardwareConcurrency`、设备与模型版本。整篇耗时受 PDF 渲染、版面、OCR 占比、公式、表格与并发共同影响。

## 5. 本地开发、更新 SDK 与打包

### A. 只修改网站，沿用本地 SDK

Windows PowerShell 7，Node.js 24，Chrome。首次或依赖锁变更才需要 npm ci。当前仓库根目录的 `dist` 与 `.staged` 是生成目录，切换 SDK 时建议先备份并使用干净的临时工作副本，避免旧文件被一并发布。

```powershell
Set-Location 'D:\CodeProjects\doc\RapidAI\next\hzkitty-web'
node --version
$env:RAPIDDOC_ROOT = (Resolve-Path '../RapidDoc').Path
$env:RAPIDDOC_WASM_DIR = (Resolve-Path '.local-sdk').Path
npm ci
if ($LASTEXITCODE) { throw 'npm ci failed' }
npm run check
if ($LASTEXITCODE) { throw 'check failed' }
npm run dev
```

访问 `http://127.0.0.1:4321/playground/` 与 `/models/`。改动外部 SDK 和静态 Worker 时重新 stage 并刷新。dev 和 build 都会写 .staged，先停止 dev 再切换。若 shell 重开，两个变量未设置时默认读取同级 RapidDoc 和网站 .local-sdk。

### B. 改了浏览器 SDK 才重编

`codex/wasm` 的 [构建说明](../../bindings/wasm/README.md)、`build/versions.json`、`package.json` 是工具版本和命令依据。Windows x64，Python 3.12、Node 24、Rust 1.98.1 MSVC、VS C++、Git、Emscripten 7.0.5。先在独立终端激活匹配的 Emscripten 环境，再执行。示例中每步失败即停。

```powershell
Set-Location 'D:\CodeProjects\doc\RapidAI\next\RapidDoc\bindings\wasm'
if ((git branch --show-current) -ne 'codex/wasm') { throw 'Check SDK branch' }
$ErrorActionPreference = 'Stop'
# PowerShell 7.3+，让外部命令的非零退出码终止本段
$PSNativeCommandUseErrorActionPreference = $true
rustup target add wasm32-unknown-unknown wasm32-unknown-emscripten
python -m pip install --target target/tools-py cmake==3.31.10 ninja==1.13.2
$env:PATH="$PWD/target/tools-py/cmake/data/bin;$PWD/target/tools-py/bin;$env:PATH"
npm ci --ignore-scripts
python build/bindgen.py
python build/tools.py
python build/prepare.py
npm run build
npm run test:pdf
# OCR 与表格页面测试先准备对应权重，按 tests/site.mjs 核对文件名
# $env:RAPIDDOC_MODELS = '本地模型目录'
# $env:RAPIDDOC_LAYOUT = '本地 pp_doclayoutv4.onnx 完整路径'
npm run test:ocr
npm run test:table-page
npm run build:release
npm run test:release
$env:RAPIDDOC_WASM_DIR = (Get-Location).Path
Set-Location '../../../hzkitty-web'
```

`test:release` 经 `tests/package.mjs` 在验证后生成 `target/release-pack.json`。用同一终端返回第 1 节核对版本，保持上述 SDK 路径，勿再执行 A 中重设 .local-sdk 的语句。跨机器需迁移候选包、解包目录、ORT 依赖与 Playwright，清单内绝对路径要同步更新。不要覆盖唯一可回滚版本。`RAPIDDOC_ROOT` 给验证脚本定位 demo 等文件，`RAPIDDOC_WASM_DIR` 指向包含 target、dist 和 node_modules 的 SDK 根目录。

### C. 构建网站、预览和 ZIP

```powershell
Set-Location 'D:\CodeProjects\doc\RapidAI\next\hzkitty-web'
npm run check
if ($LASTEXITCODE) { throw 'check failed' }
npm run build
if ($LASTEXITCODE) { throw 'build failed' }
npm run preview
```

另一终端使用相同的环境变量，默认预览地址 `http://127.0.0.1:4322/`。`npm run verify` 使用 Chrome，包含真实模型请求、下载确认和缓存验证，需允许访问魔搭，可能产生显著流量。确认验证目标是本地预览。

```powershell
Set-Location 'D:\CodeProjects\doc\RapidAI\next\hzkitty-web'
$env:SITE_URL = 'http://127.0.0.1:4322/'
npm run verify
if ($LASTEXITCODE) { throw 'verify failed' }
# 只有明确准备发布时才执行下段。ZIP 放在 dist 外，根层直接是 index.html
$ErrorActionPreference = 'Stop'
$dist = (Resolve-Path './dist').Path
$files = @(Get-ChildItem -LiteralPath $dist -File -Recurse -Force)
if ($files.Count -gt 2000) { throw 'Too many files' }
if ($files | Where-Object { $_.Length -ge 25000000 -or $_.Extension -in '.onnx','.tgz','.zip','.env','.onnx_data' }) { throw 'Unexpected artifact' }
$zip = Join-Path $PWD ("hzkitty-esa-" + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.zip')
[IO.Compression.ZipFile]::CreateFromDirectory($dist,$zip,[IO.Compression.CompressionLevel]::Optimal,$false)
$archive = [IO.Compression.ZipFile]::OpenRead($zip)
try {
  $names = $archive.Entries.FullName
  foreach ($entry in 'index.html','rapiddoc/index.html','playground/index.html','models/index.html','_headers','sdk/models.js') {
    if ($entry -notin $names) { throw "Missing $entry" }
  }
} finally { $archive.Dispose() }
Get-FileHash -LiteralPath $zip -Algorithm SHA256
```

只发布网站 dist 内容。不要上传项目根目录、.local-sdk、模型权重、node_modules、私有配置或 SDK 的 tgz。若仅有 SDK 构建产物，仍需执行网站的 stage、Astro 构建和校验。

## 6. 阿里云 ESA Pages 与域名发布

按现有 `hzkitty-esa-*.zip` 产物推定使用 ESA Pages，尚未登录阿里云核实。先确认 `hzkitty.com` 绑定的实际产品和项目。若使用 OSS、ECS 或其他托管，沿用其原发布方式，勿直接改 DNS。官网有绝对路径 `/sdk/`、`/gpu/` 和 `/assets/`，按域名根路径部署。

1. 保存线上版本号、旧 ZIP、域名绑定及响应头配置。检查 [ESA Pages 限制](https://help.aliyun.com/zh/edge-security-acceleration/esa/user-guide/what-is-functions-and-pages/)。本站脚本单文件严格小于 25,000,000 字节，另检查文件数和总包大小。
2. 打开阿里云 ESA 的函数和 Pages，进入现有网站项目。若项目支持直接上传，将上节 ZIP 或解压后的 dist 内容按界面要求作为静态产物。若走 Git 构建，先解决构建环境缺失本地 SDK 的问题，或使用已构建的静态产物。单独上传 ZIP 到普通对象存储不会自动展开为网站。
3. 先用预览域名检查根页及三个子目录，确认直接刷新也正常。检查 `/sdk/` 下 JS、WASM 及 `/gpu/` 文件返回真实二进制或脚本，不能统一回退到首页 HTML。确认后再切换生产版本。控制台若直接发布生产，先在单独测试项目验收。
4. 已绑定的域名日常发版无需重复配置 DNS。首次接入按 [阿里云域名绑定指引](https://help.aliyun.com/zh/edge-security-acceleration/esa/user-guide/domain-binding) 操作。CNAME 接入时使用控制台生成的目标值，检查已有根域记录冲突、证书及 HTTPS，再切流。勿覆盖无关解析记录。
5. 核对缓存。HTML、无指纹的 SDK JS、WASM 和模型清单应能及时更新。按需刷新变更路径，避免新 JS 搭配旧 WASM。失败时回到上一可用部署或重新上传留存的旧 ZIP，刷新缓存并重新验收。保留独立分支，回滚无需合并到 main。

### 响应头和验收

`scripts/stage.mjs` 会写入 `_headers`。托管平台是否应用该文件需以实际响应为准。若没有应用，在平台的响应头规则配置并核对页面和 Worker。隔离要求也会影响第三方资源，检查跨域模型下载能否通过 CORS。

```text
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
Cross-Origin-Resource-Policy: same-origin
```

- `.wasm` 返回 `application/wasm`，模块脚本要有 JS MIME。`/gpu/ort-<hash>.bin` 的内容由 Worker 解压，按原始二进制托管，不要把内层压缩标记为 HTTP `Content-Encoding: gzip`。用开发者工具检查是否有解压或加载错误。
- 模型清单在 stage 时转换为魔搭绝对地址。检查首次缺失时提示、拒绝时无权重请求、同模型重复使用命中缓存、清缓存后重新确认。站点域名不同会有各自的缓存。浏览器中用 `window.crossOriginIsolated` 验证隔离，用实际推理日志确认后端和线程。`navigator.gpu` 存在不足以证明正在 GPU 推理。
- 只读抽查示例，预览阶段把域名换成实际预览地址。再用浏览器做上传、原文定位、下载和移动端检查。

```powershell
$origin = 'https://hzkitty.com'
foreach ($path in '/','/rapiddoc/','/playground/','/models/','/sdk/models.js','/sdk/pdf/rapiddoc_web_pdf_bg.wasm','/assets/document-worker.js') {
  Write-Output $path
  curl.exe -sSIL --max-time 20 "$origin$path" | Select-String 'HTTP/|content-type:|cross-origin-|cache-control:'
}
```

## 7. 下一位智能体交付要求

优先给出相同输入、相同模型下 CPU 与 GPU 冷热运行的表格，附设备、浏览器、版本、实际资源摘要、识别差异、回退次数和整篇文档结果。明确哪些结论经过实测、哪些仍是假设。先审查方案，不增加 Tiny，不变更主分支原生引擎。已重新构建本地 SDK 和网站，未发布到线上。


## 第一轮示例1-论文模板整篇实测

本机 Windows、Intel Arc Graphics、Chrome 159.0.8154.108 无头模式，模型已缓存。使用网站构建产物，保留公式、表格和印章识别。每组连续跑两次，单位为秒，首轮含会话初始化，未计模型下载。原生对照使用已有 Rust 0.1.2 动态库，首轮含校准。单轮结果仅供参考。

| 14 页 | 首轮 | 热启动 |
|---|---:|---:|
| 改前 WASM 四线程双路 | 38.85 | 35.67 |
| 更新后 WASM 四线程双路 | 22.66 | 21.20 |
| 更新后版面与 OCR WebGPU | 21.47 | 12.68 |
| 原生 | 26.51 | 9.96 |

改前已有 13 页走原生文本。改后封面仍需整页 OCR，WebGPU 热启动耗时 353 ms。第 6 页区域推理 7.33 秒，与第 7 至 14 页版面预取重叠。提速包含统一 release 构建、调度、句柄复用和推理后端变化，未单独测量各项贡献。

两种浏览器后端导出的 Markdown 完全一致，共 8441 字符。去除空白、连续点线和 Markdown 图片标记后与原生一致。预览有 14 页、5 个公式、3 行表格。单图 scores-page.png 的 WASM 与 WebGPU 首轮分别为 2.648 和 4.334 秒，热启动分别为 1.847 和 0.898 秒。模拟 GPU 运行库加载失败，两轮均回退 WASM。六轮 40 行文本一致。

本次网站构建的 SHA-256 摘要如下。

- worker.js `b3e08c588be5c4fc38b94a9435fdbf118f3c14b773318ec39fc5156a14224493`
- ocr.wasm `aed2dcd03c682043902d5a75f3470f9196648f25e39331a9b685f9cb78a25961`
- layout.wasm `0c1de7a529581d75aa860e74707ec25d720e9163724655b8d2256ad96a9ea37e`


## 第二轮整篇实测与复用边界

在同一台机器上用无头 Chrome 访问本地开发地址，视口 1600 × 865，设备像素比 2。保留全部识别选项，使用已有本地模型填充 Cache Storage，耗时不包括模型下载。页面计时在初始模型授权检查后开始。下表的端到端时间从自动化选文件或点击按钮开始，到取消按钮隐藏为止。

| 示例1-论文模板.pdf | 页面显示 | 端到端 |
|---|---:|---:|
| 首次打开 | 16.23 秒 | 16.87 秒 |
| 重新上传，第一次 | 10.58 秒 | 10.83 秒 |
| 重新上传，第二次 | 10.61 秒 | 10.97 秒 |
| 当前文件重新解析，复用 14 页版面及封面 OCR | 5.16 秒 | 5.70 秒 |

四轮预览文本一致，包含 5 个公式和 3 行表格。最后导出的 Markdown 与第一轮 WebGPU 结果完全一致，JSON 没有诊断错误。完整热推理尚未稳定进入 10 秒。截图中的浏览器进程没有分阶段数据，尚无法归因 26.61 秒的具体差异。

- 版面和 OCR 默认尝试 WebGPU。模拟 GPU 运行库返回 HTTP 503，评测表格图的版面和 OCR 均回退 WASM，仍有 8 行表格。
- GPU 双路限浏览器报告至少 16 个逻辑处理器、16 GB 内存和至少 8 页的 PDF。设备信息不足时走单路 GPU。双路会额外保留模型会话和 PDFium 实例。
- 多公式并行限同等设备条件下至少 4 个公式的 PDF 页面，且公式权重已缓存。公式和表格仍使用 WASM。表格补文字时对同一裁图复用网格分数。
- 同一个 File 对象重试时，每个 Worker 最多保存 32 页、约 2 MB 序列化预测。文件变更后清空，切换加速设置时重建 Worker。每次仍经 Rust 重新规划和组装。
- 网站构建版补测。small_ocr.pdf 共 8 页，8 页均触发 OCR，首次 24.12 秒，热启动 16.28 秒。scores-page.png 输出 8 行 4 列，首次 10.90 秒，热启动 2.11 秒。math.pdf 输出两个公式，首次 10.27 秒，热启动 3.33 秒。各样本两次预览文本一致，未逐字标注准确率。


## 第三轮 WebGPU 适配与重新上传测试

本节记录第三轮实现。SDK 在 `build/gpu_graphs.py` 中根据锁定权重生成模型分段和图变换描述，前端只加载校验通过的原权重。更新权重后需要重新核对节点并生成 `src/gpu-graphs.ts`。运行 `npm run test:gpu-regions` 验证公式、表格、OCR 的 WASM、故障回退和 GPU 输出。

- 公式整图 WebGPU 在本机单图热推理约 10–14 秒。拆分后视觉编码请求 WebGPU，循环解码留在 WASM。数学讲义使用混合路径，整页热启动 2.30 秒。多路版面并发时仍用 WASM 跑公式。双路版面和两路公式同时请求 GPU 的实验中，可用内存一度不足 500 MiB，论文模板首轮 40.30 秒、热启动 21.93 秒。不能据此确定此前截图慢的唯一原因。
- 表格分割模型的双精度标量和类型转换调整为单精度，表格分割与分类均使用 WebGPU 会话，输出 8 行 4 列。扫描文字识别只合并填充宽度相同的批次，最多 18 行、合并总宽度不超过 5760。字符编号和概率交给 Rust 已有的紧凑 CTC 解码。
- 本地开发地址的论文模板测试在同一无头 Chrome 内连续选择文件四次。每次都检查全部 14 页的 WebGPU 版面计时、5 个公式、3 行表格和导出。没有点击重新解析。首轮 17.34 秒，其余 11.29、12.20、13.74 秒。权重已在本地，未统计模型下载。四份 Markdown 均与此前一致，8441 字符。
- 页面底部“版面热启动”只代表版面会话已存在。鼠标悬停查看最慢页和各阶段用时，区域阶段包含等待版面预取的时间。单独标注“复用版面”的运行不计入上述数字。当前文件的中间预测只保留在 Worker 内存里。
- 8 页扫描件对照测试只切换 OCR 模块。旧版首次 22.44 秒、热启动 25.90 秒，新版首次 34.78 秒、热启动 14.51 秒。两组导出相同。首次变慢且另两次新版热启动约 26 秒，未验证稳定提速。

## 第四轮 有界面 Chrome 全文重测

在本机独立 Chrome 测试配置中打开 http://127.0.0.1:4321/playground/ ，窗口最大化。权重已在本地，首轮包含新建会话，不计下载。连续五次通过文件输入框选择示例1-论文模板.pdf，第六次单独点重新解析。外部计时包含提交文件或点击按钮至取得预览。各阶段存在重叠，区域耗时包含等待预取。

|操作|页面计时（秒）|外部计时（秒）|14 页 WebGPU 执行合计（秒）|最低可用内存（MiB）|
|---|---:|---:|---:|---:|
|首次上传|17.90|18.546|10.577|7706|
|重新上传 1|13.29|13.716|10.340|7568|
|重新上传 2|13.55|13.694|10.379|7750|
|重新上传 3|14.09|14.167|10.568|7754|
|重新上传 4|14.55|14.750|11.274|7494|
|重新解析|14.45|14.745|11.078|7358|

六次均有 14 页 WebGPU 版面执行记录，封面执行 OCR，余下 13 页使用 PDF 原生文本，第 6 页执行 WASM 公式识别。预览含 5 个公式和 3 行表格，导出各有 6 个资源，诊断为空。Markdown 均为 8441 字符，与改动前样本一致。未逐字核定识别准确率。

已移除跨任务版面、OCR 和表格预测缓存。历史记录中的 5.16 秒复用了预测，不能用于评估完整推理。模型会话继续常驻，已就绪的模型跳过重复读取和校验。WebGPU 路径由单个版面会话预取后续页面，同时允许 CPU 处理公式，减少模型副本和资源竞争。高负载下仍可能超出 15 秒。

## 扫描件正文回退与入口边界

- 原生 Rust SDK 的 PDF 入口最终调用 `pipeline::Engine::parse_with_pagination`。C、Go（经 C ABI）、Java、Node 和 Python Rust 绑定均使用该 SDK。纯 Python 管线另见 `rapid_doc/backend/pipeline/layout_recovery.py`。
- 浏览器经 `PdfDocument::parse_page` 调度文字层和 OCR。版面模块编译同一份 `pipeline/recovery.rs`，利用整页 OCR 行判断低置信度的大图或表格是否应恢复为正文。共用行归属、置信度筛选、表格保护、段落组装和碎片恢复。原生按需裁图识别，浏览器已持有整页识别行。Emscripten 版面模块未引入原生 XY-cut，局部排序使用最近锚点。
- `rust/rapiddoc/src/lib.rs` 仍将原生 `pipeline` 和 `sdk` 排除在 wasm32 构建外。进一步统一需要把原生模型调用与决策拆开，允许浏览器异步执行推理。回归应分别对比固定模型输出下的页面组装、真实 PDF 的原始 OCR 行及导出内容。
