# RapidDoc 浏览器版架构设计

状态为设计基线，尚未发布。适用于浏览器 SDK、Playground 和构建流水线。相关材料见[开发任务清单](roadmap.md)、[实验记录](../../experiments/wasm-probe/README.md)和[原生 SDK 发布说明](../publishing.md)。

## 1. 决策与约束

对使用者提供一个异步 JavaScript SDK。内部先按已验证的编译目标分别生成模块，在 Web Worker 中按需加载。网站可直接引用本地构建产物，发版前就能联调。

- 复用现有 Rust、C、C++ 实现。允许调整构建参数、目标依赖、数据搬运、初始化、资源管理和异步调度。检测阈值、几何计算、解码、排序、阅读顺序、输出规则和模型权重保持原样。
- 优先调用现有字节入口。在依赖不兼容时下移到最近的可复用函数。若必须改变算法或公开 API，暂停该功能并单独评审。浏览器不支持的功能明确返回错误，不静默改用其他算法或上传文件。
- 浏览器构建、版本、包、凭据和失败处理独立。原生平台无需安装 Emscripten、Chrome 或浏览器 SDK 的工具链。
- 第一个里程碑是本地文件到 Markdown 的完整路径。首批样例覆盖 DOCX、XLSX、PPTX 和图片 OCR。PDF、复杂版面和旧版 Office 分功能验收。首版以 Chrome 单线程 CPU 为基线。

## 2. 已验证的边界

| 路径 | 实验证据 | 尚未证明 |
| --- | --- | --- |
| Office | 原版 rapiddoc-office 在 Chrome 解析三个嵌入文件，输出非空 Markdown。FreeType 渲染字形，TurboJPEG 解码真实 JPEG | 任意用户文件、图片附件导出、与原生结果一致性 |
| OCR | Rust ort-web 驱动 PP-OCRv6 Small，复用 Rust CTC，Chrome 单行识别得到“文档识别” | 实验只对一个水平文字区域取包围框。多行、旋转框及完整预处理仍须接回原实现 |
| 几何 | 原版 Clipper 扩边、GEOS 3.13.1 交并面积的独立浏览器样例通过 | 现有版面模块与 GEOS 的调用链 |
| PDF | 独立 PDFium WASM 打开 13 页 PDF 并渲染首页。pdfium-render 单独编译通过 | Rust 绑定与该 PDFium 二进制的 ABI、字体回调、原生文字和位图提取 |
| 组合编译 | 实验副本的 rapiddoc-pdf、rapiddoc-inference 在 Emscripten 下生成 .rlib | .rlib 是中间产物。顶层 rapiddoc 未完成浏览器链接和运行时初始化 |

更新结论时分别记录编译、最终链接、浏览器执行和原生对照四种结果。不得把实验里的源码替换脚本作为正式发布步骤。

## 3. 模块与调用路径

```text
网站或第三方应用
  └─ 浏览器 SDK（类型、输入、任务、取消、资源地址）
      └─ 专用 Worker（请求队列、模型缓存、模块生命周期）
          ├─ Office 模块   → rapiddoc-office → FreeType / TurboJPEG / Clipper
          ├─ OCR 模块      → Rust 前后处理 → Worker 异步调用 ONNX Runtime Web
          ├─ PDF 适配器    → PDFium WASM → 页文字、位图、坐标
          └─ 几何适配器   → Clipper / GEOS，按实际需要加载
```

| 目标 | 编译与接口 | 设计原因 |
| --- | --- | --- |
| wasm32-unknown-unknown | wasm-bindgen，Rust 异步导出，配套 JS 和类型声明 | 已验证 ort-web 的异步会话与张量同步。可直接使用浏览器 Fetch |
| wasm32-unknown-emscripten | emcc / em++，由配套 JS 工厂初始化，导出最小 C ABI | Rust Office 可以连同 libc、C++ 异常、字体、图片和几何库一起链接 |

同一模块内优先静态链接已经兼容的库。两个目标之间只传有明确长度的字节、张量或结构化结果，不传 Rust 引用、原生句柄和跨实例指针。不要将两套运行时链接成一个二进制，也不要在两端各维护一份解析流程。

### 3.1 拟建目录

```text
bindings/wasm/
  Cargo.toml           独立 workspace，独立 Cargo.lock
  crates/web/          wasm-bindgen 入口、异步推理适配
  crates/office/       Office 字节入口、输出及释放函数
  src/                 TypeScript API、Worker、资源加载
  build/               目标构建脚本、工具版本及校验信息
  tests/               浏览器用例和原生结果对照
  package.json         独立 npm 包，初期 private
  dist/                生成 JS、类型、WASM、资源清单和许可
```

现有 [experiments/wasm-probe](../../experiments/wasm-probe/) 只用于实验回归。正式包不依赖该目录或开发机缓存。业务逻辑继续归属现有 rust/ 模块。浏览器入口用 path 依赖引用现有 crate，不复制 Rust 源文件。需要公开内部函数时优先在所属模块内增加窄适配接口，保持原生 API 不变。

### 3.2 各模块复用策略

**Office**　从 [convert::parse_document](../../rust/rapiddoc-office/src/convert.rs) 接收内存字节、原有导出模式及公式分隔符。将解析结果和二进制附件分别返回。保留 clipper-sys 的上游版本，先在独立 workspace 使用仅修改 build.rs 平台分支的可审计补丁。构建时显式指定 Emscripten C++ 链接、异常和 TurboJPEG longjmp 配置。禁止写入 Cargo 注册表缓存。

**OCR**　沿用 [模型清单](../../rust/rapiddoc-inference/models.json) 和 [OCR 源码](../../rust/rapiddoc-inference/src/ocr/)。优先拆开同步的纯计算与依赖运行时的推理调用。Worker 初始化一次 ORT 环境，按模型复用 Session。Rust 预处理后异步推理，输出同步到 CPU 后再交由原有检测框、裁剪、组批和 CTC 代码。不要把整幅 logits 序列化成 JSON。x86 SIMD 不可用时沿用原有标量实现，单测相同键的排序和批次边界。

**ORT 依赖隔离**　原生 ort 继续使用 load-dynamic / API 23。浏览器实验使用 alternative-backend / API 24。Cargo 特性会合并，独立 workspace 也不能消除同一构建图里的冲突。先用 cargo tree -e features 确认浏览器依赖链，必要时将本机依赖声明限定到非 WASM 目标。避免把完整 rapiddoc-inference 的原生后端引入浏览器。不得把原生同步 run 在主线程阻塞等待 Promise。试验副本将 init_from 改为 init 只满足编译，实际运行仍需注册后端。

**PDF**　优先验证与 [pdfium-render 配置](../../Cargo.toml) 匹配的 PDFium WASM 导出表、内存和函数签名。完成 [rapiddoc-pdf](../../rust/rapiddoc-pdf/src/lib.rs) 的内存加载、字体、可见性符号和位图复制适配，再验证文字页和扫描页。跨实例位图必须校验行跨度、尺寸和缓冲长度。保留原生页面分类、坐标映射和 OCR 路由。若 ABI 不匹配，仅开放已验收的渲染能力，暂停完整 PDF 解析。

**几何**　同目标优先复用已有 C ABI。GEOS 由独立模块或同目标链接提供 [原有操作集](../../rust/rapiddoc-inference/src/layout/geos.rs)。保留原有有效性判定、修复及交并计算。跨模块按区域批量传坐标，几何对象由创建它的实例销毁。发布前核对每个二进制的许可和再分发要求。

## 4. SDK 合约草案

以下为接口设计，包名和最终字段仍可在首发前调整。

```ts
interface WebEngine {
  capabilities(): Readonly<Record<string, boolean>>
  parse(input: File | Uint8Array, options?: WebOptions): Promise<WebDocument>
  dispose(): Promise<void>
}
interface WebOptions {
  format?: string
  signal?: AbortSignal
  onProgress?: (event: {
    stage: "load" | "download" | "parse" | "export"
    completed: number
    total?: number
  }) => void
}
interface WebDocument {
  markdown: unknown
  middle_json: unknown
  content_list_json: unknown
  source_page_count: number
  diagnostics: string[]
  metadata: unknown
  assets: Map<string, Uint8Array>
}
```

以 [RapidDoc::parse_bytes 和 Document](../../rust/rapiddoc/src/sdk/mod.rs) 为语义基准。沿用原有 JSON 字段和类型，类型声明中的 unknown 在生成首版定义前按原生样例收窄。images、drawings 在原生结构中跳过序列化，须显式导出并校验 Markdown 引用。文件名只提供格式提示。能力表区分可用、未加载和不支持时，可用性布尔值与加载进度分别表达。

每个请求带唯一编号。单个 Worker 初期串行处理。默认保留调用者的输入缓冲，传递自有副本。C ABI 由模块提供分配、调用和释放接口，JS 在 finally 中释放输入、输出与异常对象。PDF 按页释放句柄，限制像素、解压后大小和并发量，沿用现有资源上限。取消先在阶段或页边界生效，同步调用长时间不返回时终止专属 Worker 并重建，拒收过期结果。dispose 可重复调用。

保留原生错误码与诊断。将浏览器独有的下载失败、完整性失败、不支持的能力、取消和内存不足分别报告。网页提供重试或明确提示，不回传文件、文件名、识别文字或图片。禁用推理遥测。

## 5. 分发与部署

- JS 胶水、WASM、模型、字典按版本和内容摘要关联。二进制与模型按功能下载，校验后写缓存。校验失败丢弃并提示，缓存不可用时允许仅内存运行。模型清单复用仓库 SHA256。默认不持久化用户文档和结果。
- 官网本地引用构建产物或本地 npm 压缩包。页面可单独构建，发布前用全新目录安装压缩包验证相对资源路径。模型与 SDK 分发解耦，网站部署固定产物版本，保留上一版本整套文件用于回滚。
- 先测同源 HTTPS 静态托管，设置 application/wasm，跨域资源验证 CORS。Worker 与多线程是不同能力。多线程另测跨源隔离和 SharedArrayBuffer，失败时回到单线程。WebGPU 另行验收。
- 浏览器拟用独立 npm 名称和 wasm-v* 标签。名称可用性待查。正式发版由独立手动工作流执行。现有 Node 包 rapid-doc、原生 sdk-v*、原 Python v*、两份 native.sha256 及六平台构建矩阵均不变。

## 6. 合入与回滚

仅浏览器目录的改动不得改变根 workspace、锁文件、默认特性、原生包内容或发布步骤。平台适配确需触及共享 crate 时，独立提交，按[任务清单中的原生发布保护](roadmap.md#release)对照验收。原生工作流不依赖浏览器任务成功。浏览器异常时回退浏览器资产或关闭对应功能，不回滚已发布原生包。

原生发布的 source_run_id 会校验源码差异。准备原生发布时应固定构建提交，避免在构建和打标签之间合入浏览器改动。若源码发生变化，按原流程重新构建和锁定，禁止放宽校验。

### M3 浏览器 OCR 验收

原生 CPU 和 ORT Web WASM 使用不同的浮点内核，检测分数会有微小差异。按 [模型切换验收](../../scripts/migration/accept_model_switching.py) 的分数绝对误差 ≤ 1e-5、相对误差 0 和 [原生识别测试](../../rust/rapiddoc-inference/tests/raw_recognition.rs) 的置信度绝对误差 ≤ 1e-5 验收。固定样本框坐标、文本、行序、相同排序键的组批结果和错误码要求完全一致。保留原始浮点值，不调整检测阈值。

M3 在专属模块 Worker 内通过 TypeScript 异步调用 onnxruntime-web 的 WASM CPU 后端，单线程运行。实验用的 Rust ort-web 加载器依赖页面环境，因此正式路径直接加载同源 ORT 模块。每个引擎按需加载检测、识别两个会话，取消活动任务或 dispose 时终止整个 Worker。Rust Emscripten 模块按路径复用原生 OCR 源文件及 Clipper 扩边代码。跨模块只复制张量，识别字典读取自已校验的识别模型末尾的 character 元数据。更换权重时需重新验证元数据布局、输出形状和原生一致性。

Chrome 与原生 CPU 对照共 6 组 PNG，17 行文字。文本、行序、坐标、识别置信度和同键组批一致，最大检测分差约 2.15e-6。极端宽高比两端均返回 invalid_input。JPEG 另做文字冒烟验证。复现步骤见 [浏览器绑定说明](../../bindings/wasm/README.md)。

### M4 PDFium 适配范围

P01 和 P02 使用独立的 pdfium-render 0.9.4 模块。PDFium 指针只在所属实例解引用。DocVortex 通过本地 ABI 包装函数调用 PDFium，像素使用跨内存复制。构建脚本只在 OUT_DIR 生成适配副本。pdfium-render 0.9.4 的 GetCharBox 传参为左上右下，适配层重排为 PDFium 的左右下上。

嵌入字体的中英文页、旋转页、扫描页、混合文档首页的字符、顺序、字框、图片和页坐标与原生基准一致。未嵌入 Helvetica 的 system、clip 样本使用平台替代字体，最大字框差分别为 0.720 和 0.480 pt，字符、顺序、裁剪可见性和其他字段相同。保留两侧原始数据供比较。未实现 Windows 系统字体复刻，未验证非嵌入 CJK 固定字体回退，不承诺此类文档字框一致。

### M4 按页导出

| 能力 | 当前范围 |
| --- | --- |
| PDFium | 由 Rust 从内存加载。在 Chrome Worker 两次打开 demo1.pdf，均为 13 页，首页 320 × 416，读取 532,480 字节。 |
| 分类与路由 | 复用 classification、legacy_chars、render 和 M3 OCR。范围左闭右开，按页返回后等待调用方请求下一页。Worker 退出释放独立线性内存。 |
| 版面 | PP-DocLayoutV4 使用原有 800 × 800 预处理和 6 张量解码，阈值 0.3，auto 形状。GEOS 同目标静态链接，替代原生动态库查找。 |
| 导出 | 通过 parsePdfPages 单页组装、段落拆分、Markdown 与内容列表导出。至少验证纯文本、扫描和混合 PDF。详细限制与示例见 [浏览器绑定](../../bindings/wasm/README.md)。 |

双栏样本 13 个区域的类别、次序、矩形和 Markdown 与原生一致。按 [原生 V4 比较规则](../../rust/rapiddoc-inference/src/layout/v4.rs)，分数容差 0.001、多边形坐标容差 0.1。实测最大差分别约 1.79e-7、0.000244。交叠矩形和自交四边形的面积比与原生一致。该对照使用同一页面适配层调用原生库，不代表完整桌面流水线的所有可选能力已经迁移。

浏览器构建脚本提取原生模块中的纯计算部分，依赖函数和模块边界。升级原生源码时必须重新构建并执行差分测试。GEOS 静态链接及字体再分发的许可核对属于 M5 正式打包前检查。
