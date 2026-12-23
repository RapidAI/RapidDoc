# Windows x64 PDF 基线复测

只在仓库根目录运行，测试进程串行执行。使用 CPython 3.12、JDK 17、Node 24、Go + x64 cgo 和 MSVC Rust。先确认 `JAVA_HOME` 指向 JDK，避免 Oracle 跳板进程导致峰值内存和 CPU 时间失真。模型目录由 `RAPID_MODELS_DIR` 指定，包含 PP-DocLayoutV4 和 PP-OCRv6 Small 检测、识别模型。

## 1. 准备独立目录

本机首次基线保存在 `build/pdf-p0`。复测用新目录，保留原产物。以下命令使用 PowerShell 7。由[发布构建](../../release/build.py)或其对应的本地打包步骤准备产物。不要发布、安装到全局环境或用旧 DLL 替换新包里的文件。

| 相对路径 | 内容 |
| --- | --- |
| native 和 native.zip | build_go_sdk.py 生成的 C ABI 运行库目录和部署包 |
| node | build_node_sdk.py 生成的独立包目录，包含 runtime |
| root 和 npm | npm_packages.py 分别无参数源、指定 node 为源时生成的主包和平台包，各一个 tgz |
| java | 主包、JNI 和 ORT 三个 JAR，以及 Jackson annotations 2.21、core 和 databind 2.21.4。排除 sources、javadoc 和旧版本 |
| wheel | maturin 生成的单个 Windows x64 wheel，内含 PDFium、GEOS 和授权文件 |
| bindings/wasm/target/release-pack.json（仓库内） | 浏览器执行 npm run build:release、npm run test:release 后的包索引 |

两次构建使用相同的 Cargo 特性、压缩工具和版本。记录本次 cargo 输出，避免从 target 中猜测 Rust 依赖版本。先在准备好原生编译工具的终端运行下面的构建，再用其产物按上表打包。

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$s = "$PWD/scripts/bench/pdf_sdk"
$p = "$PWD/build/pdf-candidate"
New-Item -ItemType Directory -Path $p | Out-Null
$features = @('-p','rapiddoc-python','-p','rapiddoc-java','-p','rapiddoc-c','-p','rapiddoc-node','--features','rapiddoc-python/cuda,pyo3/extension-module')
cargo build --release --locked @features --message-format=json > "$p/build.jsonl"
cargo tree -e features --locked @features > "$p/tree.txt"
cargo tree -e features --locked -p rapiddoc > "$p/rust-tree.txt"
```

## 2. 编译测试入口

Rust 直接链接上一步的共享库代码。Go 用 bindings/go 的 go.mod 和本机 x64 C 编译器。P0 使用 Zig 0.13.0，CC 设为 zig.exe 的完整路径加 ` cc -target x86_64-windows-gnu`，只在 Go 构建时设置。

```powershell
$libs = Get-Content "$p/build.jsonl" | ConvertFrom-Json |
    Where-Object reason -eq 'compiler-artifact' |
    ForEach-Object filenames | Where-Object { $_ -match '\.rlib$' }
$lib = @($libs | Where-Object { $_ -match 'librapiddoc-[a-f0-9]+\.rlib$' })
$sha = @($libs | Where-Object { $_ -match 'libsha2-[a-f0-9]+\.rlib$' })
if ($lib.Count -ne 1 -or $sha.Count -ne 1) { throw 'Check Cargo artifacts' }
rustc --edition 2021 -O -L dependency=target/release/deps --extern "rapiddoc=$lib" --extern "sha2=$sha" "$s/rust.rs" -o "$p/rust.exe"
$env:CGO_ENABLED = '1'
Push-Location bindings/go
try { go build -o "$p/go.exe" "$s/go/main.go" } finally { Pop-Location }
New-Item -ItemType Directory -Path "$p/classes" | Out-Null
javac -encoding UTF-8 -cp "$p/java/*" -d "$p/classes" "$s/Bench.java"
python -m zipfile -e (Get-ChildItem "$p/wheel/*.whl").FullName "$p/py"
```

## 3. 采样和对比

每次输出用新文件名。冷启动含进程启动、导入、引擎及模型初始化、首次解析和返回摘要。热测在第一个进程内复用引擎，计时截止到解析 API 返回。进程结束后读取 Windows 峰值工作集和累计 CPU 时间。另存 peak_commit_bytes（PeakPagefileUsage），用于区分进程提交峰值和驻留工作集峰值。历史数据缺失此项时须重新采集两边的数据。长短两种进程的 CPU 时间分开统计。C 通过 ctypes 调用并解码 JSON。只在同一入口的前后版本之间作性能判断。

```powershell
$before = "$PWD/docs/wasm/baselines/windows-x64"
foreach ($case in 'mixed','text') {
    python "$s/run.py" "$p" "bindings/wasm/tests/pdf/$case.pdf" "$p/$case.jsonl"
    python "$s/summary.py" "$p/$case.jsonl" --before "$before/$case.jsonl"
}
python "$s/inventory.py" "$p" --before "$before/inventory.json"
$env:TEST_RELEASE = '1'
$env:RAPIDDOC_MODELS = $env:RAPID_MODELS_DIR
Push-Location bindings/wasm
try {
    node "$s/browser.mjs" "$p/wasm.jsonl" wasm
    node "$s/browser.mjs" "$p/webgpu.jsonl" webgpu
} finally { Pop-Location }
```

出现 RETEST 或波动较大时，在同机交替运行旧包与新包，各用独立输出文件。历史数据用于筛查，不能代替配对复测。对照源码、模型、运行库摘要和依赖树，逐项检查包内容。包增长会让 inventory.py 退出非零，先排查压缩和构建差异。浏览器以新上下文首次解析和同页重复上传分组，记录 OCR 请求的后端、首个页面、总耗时和调用次数。检查控制台降级信息，不能仅凭请求参数判定 GPU 使用情况。

### 官网 14 页论文模板

在本机启动与被测 SDK 配套的官网开发站（127.0.0.1:4321）。先核对站点实际提供的 SDK 和 document-worker.js。以下命令在 bindings/wasm 执行，RAPIDDOC_MODELS 指向版面和 OCR 权重目录，公式模型放在 target/models。输出文件必须是新路径。

```powershell
node ../../scripts/bench/pdf_sdk/thesis.mjs target/thesis-run.jsonl 3
```

每次运行启动独立的无头 Chrome，核验并预置本地模型权重，不计网络下载。首轮创建会话，后续在同一页面重复上传同一文件。脚本验证 14 页 WebGPU 版面调用、1 页 OCR、5 个公式、3 行表格和各轮 Markdown 摘要。跨版本还需对照输入和导出摘要。页面计时与提交文件到预览完成的外部耗时分别记录。区域识别与版面预取重叠，分段耗时不能相加。
