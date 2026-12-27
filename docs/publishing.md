# 原生 SDK 发布

## 正式发布清单

默认在同一轮发布中覆盖下列所有渠道。主包与 SDK 分别使用自己的版本号。先完成六平台构建，提交该轮生成的两份 `native.sha256`，再打 SDK 标签。保留构建 ID，所有原生渠道复用同一批产物。

| 渠道 | 发布操作 | 公开验收 |
| --- | --- | --- |
| Python 主包 | `vVERSION` 触发 `publish_whl.yml` | PyPI 的 `rapid-doc` 通用版及平台 wheel |
| Docker Auto | 同步 Compose 默认版本与 Docker 文档，在发布源码根目录执行 `sh docker/push.sh auto` | Docker Hub 的 `hzkitty/rapid-doc:VERSION` 与 `hzkitty/rapid-doc:latest` 清单摘要相同，均包含 linux/amd64 和 linux/arm64 |
| Rust Python 绑定 | `publish-sdk.yml` 选择 `pypi` | PyPI 的 `rapid-doc-rust` 六平台 wheel |
| Java | 同一工作流选择 `maven` | Maven Central 的 `io.github.rapidai:rapid-doc`、六平台 JNI 与 POM 指定的 ORT 依赖 |
| Node.js | 同一工作流选择 `npm` | npm 的 `rapid-doc`、latest 标签和六个平台依赖 |
| C/C++、Go | 同一工作流选择 `github`，公开 SDK Release | 六个 ZIP 的 SHA-256、Go 模块标签及代理版本 |
| Rust | SDK Release 公开后执行 `publish-crates.yml` | crates.io 的主库、CLI 和依赖包 |
| 浏览器 WASM | 验证、打包并交付用户自行部署 | 浏览器回归和静态包完整性，当前未独立发布 npm 包 |
| RapidDoc 官网 | 同步 hzkitty-web 的版本、使用示例、功能文案和最新评分 | 检查中英文与移动端，交付阿里云静态 ZIP |

每次发布在 hzkitty-web 中设置 `RAPIDDOC_ROOT` 指向本次 RapidDoc 源码，`RAPIDDOC_WASM_DIR` 指向已验证的 `bindings/wasm`。执行 `npm run sync:release`，对照 README 的 OmniDocBench 全量结果，仅展示 Overall 最高的一行 RapidDoc 成绩，所有分项须来自同一组评测，检查各语言示例与默认模型配置，更新中英文文案。运行 `npm run check:release`、`npm run check`、`npm run build`，预览并验证页面后将 dist 目录内容打成 ZIP，确保 index.html 位于根目录。由用户上传阿里云。

确认 Python 与 SDK 两份 GitHub Releases 均公开。逐项记录版本、链接和失败项。单次 `publish-sdk.yml` 只发布一个目标，其他目标显示 skipped 时仍需独立执行。补发前先核实公共仓库和部署回执，避免重复上传已发布版本。

Java 和 Node.js 发布后在对应版本的源码上运行 `python scripts/release/verify_java_node.py`（Python 3.11+），或手动执行 `verify-java-node.yml`。脚本下载并校验公开包，核实 npm 的 latest 和各平台依赖。若运行时版本未变，Maven 发布会比较六个已上架的 ORT 包，仅复用内容一致的版本。

### Docker Auto 离线验收

在支持两个架构的 Docker 主机上运行发布脚本。两个架构分别加载本地镜像，通过默认入口启动，禁用网络且不挂载模型缓存。校验 Auto 模式、WebGPU 插件、安装版本、架构、默认模型 SHA-256、ONNX Runtime CPU 加载、健康接口、论文公式与表格、扫描件 OCR。任何一项失败都停止推送。验收成功后推送已测镜像，将同一多架构清单同时推送到版本号和 `latest` 两个标签。回读两个标签，核对清单摘要和双架构支持，在两份 Release 中写明固定版本和 `latest` 的拉取命令。不要用 Auto 版本号自动发布 GPU 镜像。

### GitHub Releases 安装区

Python 主包与原生 SDK 的两份 Release 开头都放同一份安装区，便于从任一入口直接安装。按本轮实际发布版本填写，发布后回读两份正文，逐项核实以下内容。

- Python 主包 `rapid-doc[cpu]` 和 Rust Python 绑定 `rapid-doc-rust[cpu]` 分别给出固定版本的 pip 命令，区分主包版本与 SDK 版本。
- Rust 提供默认的 `cargo add rapiddoc@版本`，单独说明仅自动下载 ORT 的 `download-runtime` 兼容模式。
- Node.js 提供 `npm install rapid-doc@版本`，Go 提供带 `@v版本` 的完整模块安装命令，Java 提供可复制的 Maven 依赖 XML。
- C/C++ 链接本轮六平台 ZIP 和接口说明，浏览器 WASM 链接对应版本的构建说明与在线体验。核实每个链接指向正确的版本。

## 0.1.3 构建

Python 主包版本为 0.9.15。本次仅发布 Python 补丁，Docker Auto 的 `0.9.15` 标签复用 `0.9.14` 镜像，容器内为 `rapid-doc 0.9.14` 和 `tokenizers 0.22.2`。原生 SDK 和各语言绑定共用 0.1.3 版本号。六平台产物和两份校验文件来自[构建 52070202290](https://github.com/RapidAI/RapidDoc/actions/runs/52070202290)。以下 0.1.2 的验收记录仅适用于原版本。

## 0.1.2 原生依赖打包

1. 更新 SDK 版本后先运行 `sdk-build.yml`。五个平台从 `scripts/release/ort-wheels.json` 固定的二进制 wheel 提取动态库和许可文件，macOS Intel 和 CUDA 沿用原归档。用户环境无需 Python。Maven 的 ORT 包版本统一管理，实际 ORT 版本记录在每个平台 JAR 的清单中。
2. 将该次构建的 `native-lock` 产物按原目录放回仓库，提交两个 `native.sha256`，再打 SDK 标签。二者均记录这次构建六个普通平台 ZIP 的 SHA-256。不允许用另一轮构建覆盖已锁定的 ZIP。
3. 发布 GitHub 产物时通过 `source_run_id` 复用上述构建。公开 SDK Release 后再发布 Rust crate 并验收 Go，草稿中的 ZIP 无法供普通用户下载。Java 和 npm 的平台包已包含运行库。

[SDK 0.1.2](https://github.com/RapidAI/RapidDoc/releases/tag/sdk-v0.1.2) 已于 2026-12-14 通过[六平台验证](https://github.com/RapidAI/RapidDoc/actions/runs/49140199924)，并已发布至 PyPI、Maven Central、npm、GitHub（Go）和 crates.io。
原 Python `rapid-doc` 使用 [rapid_doc/version.py](../rapid_doc/version.py) 中的独立版本号，通过 `publish_whl.yml` 发布。

## 0.1.1 发布记录（2026-11-06）

| 渠道 | `0.1.1` 状态 | 使用入口 |
| --- | --- | --- |
| Python / PyPI | 六个平台 CPU wheel 已发布，包含项目描述 | `pip install "rapid-doc-rust[cpu]==0.1.1"` |
| Java / Maven Central | 主包、六个平台 JNI 和 ORT CPU JAR 已发布 | `io.github.rapidai:rapid-doc:0.1.1` |
| Go / GitHub | 模块标签及六个平台 CPU 原生库 ZIP 已发布 | `go get github.com/RapidAI/RapidDoc/bindings/go@v0.1.1` |
| Rust / crates.io | 本次八个 crate 更新至 0.1.1，三个未修改 fork 保持原版本，全部已发布 | `cargo add rapiddoc@0.1.1` |
| Node.js / npm | 主包及六个平台依赖均已发布，Windows 平台包使用 `@hzkitty` scope | `npm install rapid-doc@0.1.1` |

六个平台的编译、安装、CPU ONNX 推理与七格式跨绑定一致性均通过，见[验证任务](https://github.com/RapidAI/RapidDoc/actions/runs/42180244292)。
[SDK Release](https://github.com/RapidAI/RapidDoc/releases/tag/sdk-v0.1.1) 已公开，Go 模块代理可读取 `v0.1.1`。
公开 PyPI Windows x64 wheel 另在隔离环境安装并通过 CPU ONNX 和七格式检查。

## 六平台及瘦身变更

CPU 包覆盖 Windows / Linux glibc / macOS 的 x64 和 ARM64。
Windows ARM64 使用 MSVC 构建 Rust/GEOS，Go cgo 单独使用 LLVM-MinGW；不提供 ARM64 CUDA 包。
Windows ARM64 私有 CRT 识别官方 ARM64X 混合库，实际版本写入产物来源记录，已通过原生 runner 验收。

Unix ORT 打包只提取上游真实库文件，避免把软链接展开成重复库；
Java、Go、Node 打包也过滤内容完全相同的 ORT 别名，保留 provider 和许可证。
本地 Linux x64 已验证单库加载、测试/OCR 检测/OCR 识别模型输出、七格式 Python/Node 输出一致性，
以及 npm 离线安装与自动平台加载。Linux Node 平台包实测从 61.9 MB 降到 45.3 MB（约 27%）。
Java ORT 的 Maven 打包版本为 `1.23.2-rapiddoc.1`，原生 ORT 仍为 `1.23.2`，不覆盖旧坐标。
CUDA、Alpine/musl 和浏览器 WASM 不包含在本次六平台 CPU 发布中。

## 工作流入口

| Actions 名称 | 文件 | 默认行为 |
| --- | --- | --- |
| Build native SDK packages | `sdk-build.yml` | Windows/Linux/macOS 的 x64 和 ARM64 CPU 构建、安装和七格式跨绑定对照；不发布 |
| Publish native SDK (manual) | `publish-sdk.yml` | `artifacts-only`、`publish=false`，仅生成验证产物 |
| Check or publish Rust crates (manual) | `publish-crates.yml` | 生成 11 个源码包并验证解包编译，不上传 |

新版本的源码、资源、脚本和工作流提交推送后，先运行 **Build native SDK packages**，
不需要注册发布账号。工作流读取仓库文件，不会使用开发机 `build/` 和 `.venv`。
构建成功后产物保存在 Actions Artifacts，保留 14 天。

正式发布必须同时满足：所有版本一致、工作流运行的 Git ref 为 `sdk-vVERSION`、
选择一个发布渠道，并明确勾选 `publish`。`sdk-v*` 与原 Python 的 `v*` 标签分离，
不会触发现有 Python 发布流程。此处没有自动创建版本标签，也没有 push/PR 发布触发器。

每次选择一个目标：`pypi`、`npm`、`maven` 或 `github`。凭据错误时，可重跑失败的
发布 job，保留同次运行已成功构建的 artifacts；不要改代码后覆盖已发布版本。
不同包仓库不支持跨仓库原子发布，某个平台成功不会因另一平台失败而撤销。

`publish-sdk.yml` 的 `source_run_id` 可复用成功的 `sdk-build.yml` 产物；留空才重新构建。
所选任务必须包含完整、未过期的平台产物，发布源码必须与构建源码一致（仅允许发布工作流自身和两份生成的 native.sha256 不同）。
本次六平台 CPU 产物对应任务 `42180244292`；过期后需重新构建。

`publish-crates.yml` 始终检出所选版本的 `sdk-vVERSION` 标签，工作流自身可从 `main` 运行。
`start_at` 可指定第一个尚未成功的 crate，避免重传已发布版本。
新建 crate 遇到 `429` 时会等待服务端返回的时间再试，短暂连接重置最多重试三次。
不要把仍在自动等待的任务取消后反复重开。

## 账号和 Secrets

在仓库 Settings → Secrets and variables → Actions 配置以下名称，也可放在对应
GitHub Environment。创建环境后建议限制可发布的 `sdk-v*` 标签，并配置审核人。

| 目标 | Environment | Secrets / 外部设置 |
| --- | --- | --- |
| PyPI | `sdk-pypi` | 优先使用专用 `PYPI_RUST_TOKEN`，未配置时复用 `RAPID_DOC`；两者均未配置时使用 PyPI Trusted Publisher：仓库 `RapidAI/RapidDoc`，workflow `publish-sdk.yml`，environment `sdk-pypi` |
| npm | `sdk-npm` | 各包配置同一 workflow/environment 的 Trusted Publisher；首次创建包可使用具有相应包权限的 `NPM_TOKEN` |
| Maven Central | `sdk-maven` | `MAVEN_CENTRAL_USERNAME`、`MAVEN_CENTRAL_PASSWORD`（Portal Token 生成的凭据）、`MAVEN_GPG_PRIVATE_KEY`（ASCII armored）、`MAVEN_GPG_PASSPHRASE` |
| crates.io | `sdk-crates` | `CARGO_REGISTRY_TOKEN`（新建及更新 crate 权限） |
| GitHub Releases / Go | `sdk-github` | 自动提供的 `GITHUB_TOKEN`，不手填 |

crates.io 发布账号还需完成邮箱验证。npm 首次 token 发布需要相应包的写入权限及 Bypass 2FA，或使用已配置的 Trusted Publisher。
Maven 还需在 Central Portal 验证 `io.github.rapidai` 命名空间，并公开 GPG 公钥。
保留原 Python 使用的 `RAPID_DOC` Secret。新工作流可复用其中的账号级 PyPI Token，无须重复配置；原 Python 发布流程不变。

凭据不进入构建 job，也不写入源码或 artifacts。构建不需要这些发布 Secrets。
参考：[PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/using-a-publisher/)、
[npm Trusted Publishing](https://docs.npmjs.com/trusted-publishers/)、
[Central Portal API](https://central.sonatype.org/publish/publish-portal-api/)。

## 平台和运行库

默认构建 Windows / Linux glibc / macOS 的 x64 和 ARM64 CPU 包，macOS 最低目标为 14。原生代码保留 CUDA 能力，但
CPU 产物不携带 GPU ORT 和自定义 CUDA 算子，不能当作完整 GPU 部署包。
Python wheel 不捆绑 ORT，仍由 `[cpu]`、`[gpu]` 或显式运行库提供；构建安装检查
只通过隔离运行库目录供给 ORT，不依赖 Python `onnxruntime` 模块。

ORT 固定为 1.23.2，下载官方归档并校验已记录 SHA256；PDFium 来自
`pypdfium2==5.10.1`，GEOS 来自 `shapely==2.1.2`，保留原始许可与匹配源码。
Linux wheel 使用 auditwheel 根据实际依赖确定兼容标签；本次为 `manylinux_2_35_x86_64`（glibc 2.35+）和 `manylinux_2_38_aarch64`（glibc 2.38+）。
macOS wheel 使用 delocate 检查和修复依赖，发布标签为 `macosx_14_0_x86_64` / `macosx_14_0_arm64`；实际安装验证在 macOS 15 runner 上运行。
不能仅修改文件名降低运行库的系统要求。

Windows 私有 CRT 仍执行现有 **14.51 x64** 检查。托管 runner 若没有该版本，
需要提供合规的 Visual Studio redist 路径；可设置 Actions Variable
`WINDOWS_CRT_REDIST_DIR`，不接受 System32 作为分发来源，也不跳过兼容检查。

### CUDA 可选构建

默认关闭 `include_cuda`。启用后额外需要两台专用 self-hosted runner：

- Linux：`self-hosted, Linux, X64, rapiddoc-cuda`
- Windows：`self-hosted, Windows, X64, rapiddoc-cuda`

工作流不会自动注册或改动现有 GPU 业务服务器。应使用隔离 runner 工作目录，
不能把业务部署目录作为 Actions checkout。

配置 Variables：`CUDA_OPERATORS_LINUX`、`CUDA_OPERATORS_WINDOWS`，值是相应
runner 上审核过的自定义算子 bundle 目录。目录内必须有 `manifest.json`，例如：

```json
{
  "platform": "linux-x86_64-cuda",
  "files": {
    "libonnxruntime_ops.so": "文件的完整 SHA256",
    "licenses/THIRD_PARTY_NOTICES.txt": "文件的完整 SHA256",
    "licenses/third-party-notices.json": "文件的完整 SHA256"
  }
}
```

Windows 对应 DLL 名为 `onnxruntime_ops.dll`。本工作流校验、复制算子库，
不从未固定版本的网络位置下载算子，不把它冒充成新编译结果。
打包后的基本安装测试使用 CPU；实机 CUDA 推理、性能和精度验收是单独阶段。
未配置这些 runner 时不要勾选，否则相应任务会等待 runner。

## 各语言产物

- **Python**：`rapid-doc-rust`。每个 OS 只上传一个 wheel；启用 CUDA 构建时选择
  包含自定义算子的版本，不把两个同名 wheel 同时上传。PyPI 不上传当前缺少
  独立构建运行库准备流程的 sdist。
- **npm**：公开入口仍是 `rapid-doc`；CPU 包作为精确版本的 optionalDependencies：
  `@hzkitty/rapid-doc-win32-x64`、`rapid-doc-linux-x64-gnu`、`rapid-doc-darwin-x64`、`rapid-doc-darwin-arm64`、`rapid-doc-win32-arm64`（npm alias 指向 `@hzkitty/rapid-doc-win32-arm64`）、`rapid-doc-linux-arm64-gnu`。Windows x64/Linux x64 CUDA 包分别增加 `-cuda` 后缀（Windows x64 保留 `@hzkitty/` scope），
  用户显式安装并通过 `config.device='cuda'` 选择，不给所有 CPU 用户下载 GPU 库。
  standalone tarball 的原有 `runtime/` 查找方式保留。发布平台包后才发布入口包，
  正式版本 npm dist-tag 使用 `latest`；包名所有权需发布前确认。
- **Java**：一个 JVM SDK、平台 JNI classifier JAR、独立 ORT classifier JAR；
  生成 sources/javadoc、签名及校验文件后，按 Maven 仓库目录结构一次提交 Central。
  如果超时，先查看 receipt 中的 deployment ID，避免重复提交相同版本。
- **Go / C ABI**：工作流创建 GitHub draft prerelease，携带平台原生 SDK ZIP，并创建
  `bindings/go/v0.1.2` 标签。核对并公开草稿后，再验证 Go 首次调用时自动下载并校验对应平台的 ZIP。
- **Rust crates**：11 个包按依赖顺序发布，包括独立命名的
  `rapiddoc-docvortex-core`、`rapiddoc-docvortex-pdfium-paths`、`rapiddoc-lopdf`。
  本地修改仍保留，不替换成未修改的上游实现。内部依赖同时声明路径和精确版本，
  消费者安装时使用 crates.io 版本。
  `python scripts/release/crates.py` 默认只打包验证，使用 Cargo 多包临时 registry
  验证尚未发布的依赖；本地未提交时可加 `--allow-dirty`。
  显式 `--publish` 才会上传，并要求干净 checkout、匹配的 SDK tag 和 Token。
  包内保留运行所需 JSON、字体、模型及许可证，仓库中的回归夹具不作为生产依赖。
  `ready` 表示静态依赖检查通过，`verified` 表示解包编译通过；实际名称所有权和
  上传权限仍由 crates.io 发布时校验。

## 验证范围

本机 helper 测试及工作流语法检查通过；GitHub Actions 已完成六个平台的实际构建与安装验证。
Python、Maven、Go/GitHub、Rust 已公开发布，npm 的部分发布状态见本页顶部。
CI 七格式检查比较同平台 Python/Java/Go/Node 的 Markdown、middle JSON、
content list 和图片哈希，避免把 Windows/Linux 渲染差异误判为绑定差异。
它不替代完整 OCR/版面/公式/表格精度、速度和 CUDA 实机验收。

## 发布平台限制

- 原 npm 包名 `rapid-doc-win32-x64` 被包名反垃圾检测拒绝，申诉可继续保留。下一次构建改用 `@hzkitty/rapid-doc-win32-x64`，主包名和其他平台包名不变。发布前确认 Token 有该 scope 下包的写入权限；脚本已使用 `--access public`。改名需要重新构建平台包及主包，不能直接重用旧名称的 tarball；scope 仍可能受到反垃圾审核。
- crates.io 新建 crate 可能限流，按返回的重试时间等待；已发布版本不可覆盖。
- Maven Central 按组织统计月度发布大小、文件数和版本数。首次上传的 JAR 约 213 MB，其中原生解析库约 139 MB、ORT 约 73 MB。开源多平台项目可以申请提额或豁免，具体额度查看 Usage Center。后续应复用未变化的 ORT 版本，避免重复上传已发布坐标。参见[官方限制与豁免说明](https://central.sonatype.org/publish/maven-central-publishing-limits/)。
