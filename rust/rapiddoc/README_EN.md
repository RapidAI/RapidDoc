# RapidDoc Rust SDK

[English](README_EN.md) | [中文](README.md)

Use the shared `rapiddoc` crate directly. The same SDK backs the Python, Java,
Go and Node.js bindings without copying model policy or parsing algorithms.

This guide covers SDK `0.1.2`. See the [publishing guide](../../docs/publishing.md) for registry availability and six-platform CPU acceptance status.
After publication, use the crates.io dependency below and download native runtime bundles from the [SDK Release](https://github.com/RapidAI/RapidDoc/releases/tag/sdk-v0.1.2).

## Bundled runtime

Published crates with pinned SDK checksums enable `bundled-runtime` by default. Cargo downloads and verifies the platform ZIP containing ORT, PDFium and GEOS. For offline builds set `RAPIDDOC_NATIVE_ARCHIVE` to the matching local ZIP. Ship the extracted runtime in a `runtime` directory beside the deployed executable. Disable default features to manage libraries yourself. Source builds without release checksums skip the download.

## Standalone ORT installation (0.1.1 compatible)

The explicit `download-runtime` feature takes precedence over the complete native bundle.

For a Rust application, enable `download-runtime` to download and verify the official ORT 1.23.2 archive during Cargo build (Windows MSVC x64/ARM64 / Linux glibc x64/ARM64 / macOS Intel and Apple Silicon CPU):

```toml
[dependencies]
rapiddoc = { version = "0.1.2", features = ["download-runtime"] }
# For GPU use features = ["download-runtime", "cuda"] instead.
```

You can also run `cargo add rapiddoc@0.1.2 --features download-runtime`. For source development, replace the version with `path = "../RapidDoc/rust/rapiddoc"`. The feature remains opt-in: language bindings provide their own runtime distribution and do not trigger this download. No Python installation is needed. GPU downloads contain GPU ORT, but NVIDIA drivers and compatible CUDA/cuDNN must already be available.

Downloads are cached in Cargo build output and verified against pinned upstream SHA-256 digests. For offline builds, set `RAPIDDOC_ORT_ARCHIVE` to the same official release archive; its checksum is still verified. Explicit external library paths override bundled discovery. The installed bundle, including provider libraries and required notices, is copied to `target/<profile>/runtime` (also next to examples/tests). Ship that `runtime` directory alongside the executable; a build-machine absolute path is not a deployment substitute. Cleaning Cargo output removes this cache. This feature installs ORT only; PDFium/GEOS and optional CUDA custom operators still come from RapidDoc's platform runtime bundle.

```rust
use rapiddoc::{RapidDoc, RapidDocConfig, RuntimeResources, ParseOptions};

let config = RapidDocConfig::default()
    .layout_model("pp_doclayoutv3")
    .formula_model("rapid_formula_m")
    .table_model("unet_slanet_plus");
let resources = RuntimeResources {
    bundle_dirs: vec!["runtime".into()],
    ..Default::default()
};
let mut engine = RapidDoc::new(config, resources);
let result = engine.parse("document.pdf", &ParseOptions::default())?;
println!("{}", result.markdown.as_str().unwrap_or(""));
```

`Config` defaults match the Python binding: auto parsing, 64 pages per window, 200 DPI, formula and table recognition enabled, V4 layout, M formulas, LynxTSR FP32 tables, and model fallback disabled. The SDKs share model aliases, validation, session settings, and the `layout_config`, `ocr_config`, `formula_config`, `table_config` and `image_config` configuration maps.

`ParseOptions.end_page` is exclusive. Python's inclusive `end_page_id` is converted at its adapter. `image_dir_name` and `draw_layout`/`draw_span`/`draw_line_sort` control output references and optional vector PDFs. Result fields include Markdown, middle data, content list, images and drawings; the SDK returns data without imposing a filesystem writer. `Middle` retains the typed Office tree or PDF tree until serialization; images retain their Vec/Arc ownership without an additional copy.

DOC/DOCX/XLS/XLSX/PPT/PPTX use the same `parse`/`parse_bytes` methods and initialize no PDF or model sessions. PDF inputs require the platform's release PDFium/ORT/GEOS libraries, plus CUDA operators when enabled. `RuntimeResources` accepts package directories or explicit library paths, model directory and a download switch. It does not depend on a Python installation or search a development checkout. Original model downloads, hashes and cache paths use the existing shared model store.

`warmup` and parsing use the same native registry. Only relevant configured models are warmed; TATR alone does not warm UNET/classifiers. `loaded_model_roles` supports verification. `configure` retains unchanged model bindings and invalidates only roles whose model/session settings changed. Resource and model failures propagate; requested CUDA is not silently replaced by CPU. Progress and optional host device preparation hooks are available through `parse_with_host`/`warmup_with_host`; ordinary Rust callers use `parse`/`parse_bytes`/`warmup`.

For native CUDA builds, enable the `rapiddoc/cuda` feature and provide GPU ORT/CUDA runtime libraries. Default builds are CPU; requested CUDA never silently falls back.

Local workspace example:

```powershell
cargo run --release -p rapiddoc --example parse_document -- tests/migration/inputs/synthetic.docx
cargo run --release -p rapiddoc --example parse_document -- document.pdf path/to/release/runtime
```

The crates.io package is `rapiddoc`; local first-release packaging is checked with `python scripts/release/crates.py --allow-dirty`. This command verifies the source archives without publishing. Native build prerequisites are a C/C++ toolchain, CMake and NASM (MSVC on Windows; GCC/Clang on Linux; Xcode Command Line Tools on macOS). Platform PDFium/GEOS/ORT libraries remain separate runtime resources; a successful Cargo build does not install them. See the repository publishing guide for the manual release workflow. Current per-channel publication status is tracked in the [publishing guide](../../docs/publishing.md).

`parse`/`parse_bytes`/`warmup` take `&self`: an `Arc<RapidDoc>` can serve concurrent requests. Office parsing is request-local. PDFium remains protected, and each shared model session serializes its own inference. OCR body preparation and decoding run outside that session lock without copying full logits. Configuration changes require `&mut self`; cloned engines preserve active configuration snapshots. Do not synchronously reenter parsing from a progress callback. Concurrent writers must use distinct output paths.

`engine.parse("https://example.com/report.pdf", &options)` also accepts HTTP/HTTPS input. The shared loader follows HTTP redirects, reports download events, propagates HTTP errors and uses 60-second connect/response/read timeouts. It reads into memory without a disk cache or a separate default size limit. Downloaded results include `metadata.source_name` for binding output names.

## Batch scheduling

`parse_batch` shares models and returns results in input order. Set `RapidDocConfig.max_workers` to 2 for concurrent documents (default 1). With `pipeline_parallel: None`, CUDA detection overlaps with formula processing across page groups. Use `Some(true)` or `Some(false)` to override. RapidFormula-M runs on CPU when DirectML is selected.
