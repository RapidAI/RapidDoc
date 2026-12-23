"""Turn measurements of the installed Release tarball into a reviewable record."""

from pathlib import Path
import json
import sys
from statistics import median

root = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((root / "target" / name).read_text(encoding="utf8"))


def main():
    run = load("preview-chrome.json")
    pack = load("release-pack.json")
    assert run["integrity"] == pack["integrity"] and run["rollback"]
    sizes = load("release-sizes.json")
    total = [sum(col) for col in zip(*sizes.values())]
    lines = [
        f"# 浏览器 Release 本机验收 · {run['version']}",
        "",
        f"Chrome {run['browser']}，Windows x64，本地 HTTPS，单线程 WASM CPU。测试本地 npm 包，模型从另一个回环端口读取。",
        "",
        f"包完整性 `{run['integrity']}`",
        "",
        "## 耗时与内存",
        "",
        "| 样本 | 首次调用 ms | 后四次中位数 ms | 5 次连续调用 ms |",
        "| --- | ---: | ---: | --- |",
    ]
    for key, label in [("office", "equations.docx"), ("ocr", "mixed.png")]:
        ms = run[key]["ms"]
        lines.append(f"| {label} | {ms[0]} | {median(ms[1:]):.2f} | {ms} |")
    lines.extend(
        [
            "",
            f"首次调用包含模块初始化和本地资源请求。混合 PDF 两页分别耗时 {run['pdf'][0]} 和 {run['pdf'][1]} ms，第二页内容不同。取消 OCR 收到 AbortError，重试命中两份模型缓存并识别成功。",
            "",
            f"Chrome 测试结束时，仍存活的渲染进程中最高的历史峰值工作集为 {run['rendererPeakMiB']} MiB。该数值含浏览器和页面开销，不能表示各 WASM 堆之和，也可能漏掉已经退出的进程。",
            "",
            "首页只加载入口及缓存代码，未取模型或 WASM。验证了 COOP、COEP、精确来源 CORS、WASM MIME、版本目录切换和回滚。两个目录使用同一份包，验证的是缓存和路由行为。",
            "",
            "## 运行时字节数",
            "",
            "不含类型、文档、权重和许可文件。Gzip 级别 9，Brotli 质量 5。",
            "",
            "| 模块 | 原始 | Gzip | Brotli |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for name, (raw, gz, br) in [*sizes.items(), ("合计", total)]:
        lines.append(f"| {name} | {raw:,} | {gz:,} | {br:,} |")
    for platform, label in [
        ("firefox", "Windows Firefox"),
        ("webkit", "Windows Playwright WebKit"),
        ("mobile", "Chrome 模拟 Pixel 7"),
    ]:
        path = f"preview-{platform}.json"
        if not (root / "target" / path).exists():
            continue
        sample = load(path)
        if sample["integrity"] != pack["integrity"]:
            continue
        assert sample["rollback"] and sample["retry"]["ok"]
        cache = "命中两份缓存" if sample["retry"]["hits"] == 2 else "需重新下载模型"
        lines.extend(
            [
                "",
                f"{label} {sample['browser']} 通过 Office、OCR、取消重试和版本回滚。重试时{cache}。",
            ]
        )
    lines.extend(
        [
            "",
            "Windows WebKit 和模拟视口不代表 Safari 或移动真机。PDF 测量仅在桌面 Chrome 进行。",
        ]
    )
    destination = (
        "target/release-results.md"
        if "--ci" in sys.argv
        else "../../docs/wasm/release-results.md"
    )
    (root / destination).write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
