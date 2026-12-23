# RapidDoc 浏览器技术验证

独立 Cargo workspace，未改动主仓库的依赖和发布配置。此实验只验证浏览器运行路径，不能作为生产 SDK。

## 复现

在本目录执行。需要 Chrome、Node.js、Rust、带 onnx 的 Python 环境，以及与 Cargo.lock 匹配的 wasm-bindgen CLI 0.2.129。Windows PowerShell 可用 npm.cmd。

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.129 --locked
npm ci --ignore-scripts
python prepare.py
npm run build
npm test
```

prepare.py 从仓库模型清单获取 PP-OCRv6 Small 检测、识别模型，核对 SHA256，提取识别字典。模型及生成的 JS/WASM 位于忽略的 assets 目录。若已有同名文件但校验失败，先检查本地文件及清单版本。

测试通过 Playwright 在无头 Chrome 中运行，拦截页面请求并从本地提供所有资源，屏蔽外部请求。无需启动 HTTP 服务。此方式未覆盖真实 CDN、CORS、缓存及多线程隔离配置。中文测试依赖本机中文字体。

## Windows / Chrome 159 实测

- 用 @embedpdf/pdfium 打开 demo/pdfs/demo1.pdf，断言共 13 页，渲染首页到 320×416 位图并检查像素变化。
- 浏览器 Canvas 绘制“文档识别”，Rust 通过 ort 2.0.0-rc.15 的 alternative-backend 和 ort-web 0.5.0 调用本地 onnxruntime-web 1.31.1。检测热力图取阈值 0.5 以上的单个包围框，扩边裁剪后送入识别模型，复用仓库原有 ctc.rs 解码，断言结果精确匹配。
- 两个模型共享一个 Environment，关闭遥测。每次推理单独创建 Session。输出毫秒数包含会话初始化，不含模型读取，不用于性能对比。
- PDF 渲染和 OCR 是独立样例。尚未实现任意页面多行检测、旋转框、版面分析或完整 PDF 转 Markdown。

## 主仓库检查

在仓库根目录逐个执行 `cargo build --locked --target wasm32-unknown-unknown -p <包名>`。

| 包 | 结果 |
| --- | --- |
| rapiddoc-core | 成功 |
| rapiddoc-inference | getrandom 0.3.4 缺少 WASM 后端配置 |
| rapiddoc-pdf | getrandom 0.4.3 缺少 wasm_js |
| rapiddoc-office | turbojpeg-sys、freetype-sys、clipper-sys 原生构建失败 |

以上仅为已触发的错误。单独用主仓库同款 pdfium-render 0.9.4（禁用默认特性，启用 pdfium_7350、thread_safe）执行 wasm32-unknown-unknown 的 cargo check 通过，尚未用它对接浏览器 PDFium 模块。

## 第二轮：原生依赖和 Office

Windows x64、Rust 1.98.1、Emscripten 7.0.5、CMake 3.31、Ninja、Chrome 159。所有生成文件和适配副本都在仓库根目录 target/wasm-deps。脚本不写回 Rust 源码、Cargo 注册表或主仓库锁文件。

### 复现

在已激活上述工具链的 PowerShell 中进入 experiments/wasm-probe。脚本针对 Windows 版 emcc.exe / em++.exe。此机器也可以直接复用 target/wasm-deps/install 内的本地工具链。需要可用的 Python、Node、Chrome 和 Git 工作区内的示例文件。

```powershell
rustup target add wasm32-unknown-unknown wasm32-unknown-emscripten
npm ci --ignore-scripts
python build_deps.py
```

可单独执行 `python build_deps.py test` 重跑已构建的 C/C++ 和 Office 浏览器样例。先前的 OCR 和 PDFium 测试仍由 `npm test` 执行。两个测试使用不同的模块，不共用线性内存。

| 构建阶段 | 验证范围和结果 |
| --- | --- |
| pure | wasm32-unknown-unknown 依赖构建通过。包括 rapiddoc-core/native/render、本地 lopdf、pdfium-render、tokenizers、imageproc。为 getrandom 0.2/0.3/0.4 分别启用 js/wasm_js/wasm_js，并启用 tokenizers 的 unstable_wasm。未执行这些库的完整测试。 |
| jpeg | 以仓库锁定的 turbojpeg-sys 1.2.0 自带源码编译 libturbojpeg.a。禁用本机 SIMD，设置 SUPPORT_LONGJMP=wasm。 |
| seal | 原版 Clipper 6.4.2 和 seal_offset.cpp 在 Chrome 执行矩形扩边，输出 12 个点，坐标范围从 0…100 扩至 −5…105。 |
| geos | 仓库随附 GEOS 3.13.1 由 CMake 编译。通过编译参数补充标准库头文件。Chrome 验证矩形交集面积 25、并集面积 175。尚未对接 layout/geos.rs 的动态符号表。 |
| office | 原版 rapiddoc-office 通过 wasm32-unknown-emscripten 链接。仅在 clipper-sys 0.8.0 临时副本的 build.rs 增加 Emscripten 分支，使用 C++ 链接及 WASM 异常处理。 |
| adapt | rapiddoc-pdf 和 rapiddoc-inference 的实验副本生成 wasm32-unknown-emscripten Rust 库。只验证编译，未生成可用的完整 SDK。 |

### Chrome 结果

- FreeType 从 aileron-default.ttf 加载并栅格化字形 A。TurboJPEG 解码 table_14_90.jpg，尺寸 606×864，像素非单色。
- 直接调用 Rust 的 convert::parse_document。equations.docx 输出 1 页、2232 字节 Markdown，xlsx_05_table_with_title.xlsx 输出 1 页、626 字节，powerpoint_sample.pptx 输出 4 页、1672 字节。测试断言页数为正、Markdown 非空，未做逐字一致性对比。文件在构建时嵌入。调试版去除调试信息后约 41 MiB，含测试数据，不能据此推断发布体积。
- 旧版 DOC、XLS、PPT、其他浏览器、GPU、复杂文件及内存上限未验证。x86 专用排序在 WASM 下使用项目已有的标量路径，还需检查相同键的排序差异。

### 仍需实现的接口

1. PDF 副本将两处 bind_to_library 改为 bind_to_system_library，两处位图裸指针访问改为复制到 Vec 并检查长度。现有文件路径、字体符号和可见性接口仍依赖本机环境。要验证匹配的 PDFium WASM 导出、初始化及字体回调。
2. 原有 ureq/rustls 依赖在 Emscripten 遇到 ring 随机源错误。实验副本仅为编译移除 rustls 功能，不执行任何网络请求。正式浏览器端应由 Fetch 通过 HTTPS 获取并校验模型，保留原生端 TLS 配置。
3. 推理副本将 ort 的 load-dynamic/API 23 换为 alternative-backend/API 24，两处 init_from 换为 init。还需注册可用后端。第一轮 ort-web 异步推理使用 wasm32-unknown-unknown，不能直接当作 Emscripten 的同步实现。
4. 建议由同一 JS 入口按需加载 Office、OCR、PDFium，先打通浏览器内存传入文件和返回 Markdown，再逐步接入模型、字体和几何接口。完整 rapiddoc 顶层库尚未链接。
