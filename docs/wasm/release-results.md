# 浏览器 Release 本机验收 · 0.1.0-alpha.1

Chrome 159.0.8154.108，Windows x64，本地 HTTPS，单线程 WASM CPU。测试本地 npm 包，模型从另一个回环端口读取。

包完整性 `sha512-nQEdjS6UG9HEVGLeMQ/hmzFeqzEjQSCLpQRnb8f0ucudcSDl0l2kwCcpKdJa8OB3N8MEha4QY6/duF3tUUnrXA==`

## 耗时与内存

| 样本 | 首次调用 ms | 后四次中位数 ms | 5 次连续调用 ms |
| --- | ---: | ---: | --- |
| equations.docx | 121.9 | 5.80 | [121.9, 5.4, 7.2, 6.2, 4.8] |
| mixed.png | 994.4 | 333.15 | [994.4, 336.6, 318.5, 331.5, 334.8] |

首次调用包含模块初始化和本地资源请求。混合 PDF 两页分别耗时 8221 和 6426 ms，第二页内容不同。取消 OCR 收到 AbortError，重试命中两份模型缓存并识别成功。

Chrome 测试结束时，仍存活的渲染进程中最高的历史峰值工作集为 916 MiB。该数值含浏览器和页面开销，不能表示各 WASM 堆之和，也可能漏掉已经退出的进程。

首页只加载入口及缓存代码，未取模型或 WASM。验证了 COOP、COEP、精确来源 CORS、WASM MIME、版本目录切换和回滚。两个目录使用同一份包，验证的是缓存和路由行为。

## 运行时字节数

不含类型、文档、权重和许可文件。Gzip 级别 9，Brotli 质量 5。

| 模块 | 原始 | Gzip | Brotli |
| --- | ---: | ---: | ---: |
| bridge.js | 1,522 | 642 | 598 |
| cache.js | 2,841 | 1,119 | 1,043 |
| index.js | 6,750 | 1,813 | 1,741 |
| layout-engine.mjs | 3,081 | 1,151 | 1,086 |
| extras.js | 57,193 | 16,225 | 15,696 |
| extras.wasm | 3,046,475 | 1,083,413 | 885,498 |
| extras-worker.mjs | 3,686 | 1,548 | 1,437 |
| layout.js | 55,484 | 16,064 | 15,519 |
| layout.wasm | 3,127,104 | 1,139,424 | 955,107 |
| models.js | 1,676 | 626 | 598 |
| ocr-engine.js | 2,914 | 1,064 | 992 |
| ocr.js | 55,115 | 15,888 | 15,343 |
| ocr.wasm | 752,896 | 294,738 | 270,135 |
| office.js | 60,474 | 17,033 | 16,493 |
| office.wasm | 10,679,454 | 4,106,569 | 3,502,416 |
| ort/ort-wasm-simd-threaded.mjs | 24,738 | 9,216 | 8,849 |
| ort/ort-wasm-simd-threaded.wasm | 14,848,852 | 3,827,372 | 2,942,552 |
| ort/ort.wasm.min.mjs | 53,725 | 17,191 | 16,586 |
| pdf/index.browser.js | 293,211 | 62,757 | 58,379 |
| pdf/inspect.mjs | 1,745 | 691 | 640 |
| pdf/pages.mjs | 2,573 | 1,072 | 996 |
| pdf/pdf.mjs | 2,086 | 926 | 865 |
| pdf/pdfium.wasm | 4,646,932 | 2,148,004 | 1,955,717 |
| pdf/rapiddoc_web_pdf.js | 23,998 | 5,369 | 5,187 |
| pdf/rapiddoc_web_pdf_bg.wasm | 6,980,622 | 1,401,687 | 1,055,573 |
| sessions.js | 3,675 | 1,294 | 1,215 |
| web/rapiddoc_web.js | 4,730 | 1,463 | 1,383 |
| web/rapiddoc_web_bg.wasm | 21,481 | 9,077 | 8,489 |
| worker.js | 1,171 | 513 | 473 |
| 合计 | 44,766,204 | 14,183,949 | 11,740,606 |

Windows Firefox 162.0.1 通过 Office、OCR、取消重试和版本回滚。重试时命中两份缓存。

Windows Playwright WebKit 27.2 通过 Office、OCR、取消重试和版本回滚。重试时需重新下载模型。

Chrome 模拟 Pixel 7 159.0.8154.108 通过 Office、OCR、取消重试和版本回滚。重试时命中两份缓存。

Windows WebKit 和模拟视口不代表 Safari 或移动真机。PDF 测量仅在桌面 Chrome 进行。
