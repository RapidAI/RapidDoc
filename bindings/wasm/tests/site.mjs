import { gzipSync } from "node:zlib";
import { chromium } from "playwright-core";
import { readFileSync } from "node:fs";
import { createServer } from "node:http";

import assert from "node:assert/strict";

const models = process.env.RAPIDDOC_MODELS ?? "target/models";

export async function withSite(test, script, isolated = false) {
  const unexpected = [];
  const dist = process.env.TEST_RELEASE
    ? JSON.parse(readFileSync("target/release-pack.json")).dir + "/dist"
    : "dist";
  const extra = new Set(
    Object.values(JSON.parse(readFileSync("tests/extras.json"))).flatMap(
      (v) => [v.model, v.head].filter(Boolean).map((m) => "/models/" + m.filename),
    ),
  );
  const server = createServer((req, res) => {
    const path = req.url;
    if (isolated) {
      res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
      res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
      if (path === "/probe/gpu.bin")
        return res.end(gzipSync(readFileSync(
          "node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.wasm",
        ), { level: 1 }));
      if (
        /^\/probe\/(ort\.webgpu\.min\.mjs|ort-wasm-simd-threaded\.asyncify\.(wasm|mjs))$/.test(
          path,
        )
      )
        return res
          .writeHead(200, {
            "Content-Type": path.endsWith(".wasm")
              ? "application/wasm"
              : "text/javascript",
          })
          .end(
            readFileSync("node_modules/onnxruntime-web/dist/" + path.slice(7)),
          );
    }
    if (extra.has(path)) {
      try {
        return res.end(readFileSync("target" + path));
      } catch {
        return res.writeHead(404).end();
      }
    }
    if (path === "/columns.png")
      return res.end(readFileSync("tests/layout/columns.png"));
    if (path === "/run.js" && script)
      return res
        .writeHead(200, { "Content-Type": "text/javascript" })
        .end(script);
    if (path === "/models/pp_doclayoutv4.onnx")
      return res.end(
        readFileSync(
          process.env.RAPIDDOC_LAYOUT ?? models + "/pp_doclayoutv4.onnx",
        ),
      );
    if (path === "/models/rapid_formula_pdf.onnx") {
      try {
        return res.end(
          readFileSync(
            process.env.RAPIDDOC_FORMULA_PDF ?? models + "/rapid_formula_pdf.onnx",
          ),
        );
      } catch {
        return res.writeHead(404).end();
      }
    }
    if (path === "/site")
      return res
        .writeHead(200, { "Content-Type": "text/html" })
        .end(readFileSync("tests/site/index.html"));
    if (path === "/")
      return res
        .writeHead(200, { "Content-Type": "text/html" })
        .end("<input type=file>");
    const model = /^\/models\/(PP-OCRv6_(?:det|rec)_small.onnx)$/.exec(path);

    if (path === "/thesis.pdf")
      return res.end(readFileSync("../../demo/pdfs/示例1-论文模板.pdf"));
    if (path === "/demo1.pdf")
      return res.end(readFileSync("../../demo/pdfs/demo1.pdf"));
    if (path === "/demo2.pdf")
      return res.end(readFileSync("../../demo/pdfs/demo2.pdf"));
    if (path === "/scan05.pdf")
      return res.end(readFileSync("../../demo/pdfs/05.pdf"));
    if (/^\/(text|mixed|scan|encrypted)\.pdf$/.test(path))
      return res.end(readFileSync("tests/pdf" + path));
    if (!model && !/^\/((ort|pdf)\/)?[\w.-]+\.(m?js|wasm)$/.test(path))
      return res.writeHead(404).end();
    try {
      const data = readFileSync(model ? models + "/" + model[1] : dist + path);
      res
        .writeHead(200, {
          "Content-Type": model
            ? "application/octet-stream"
            : path.endsWith("wasm")
              ? "application/wasm"
              : "text/javascript",
          "Content-Length": data.length,
        })
        .end(data);
    } catch (e) {
      console.error(e.message);
      res.writeHead(404).end();
    }
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const origin = "http://127.0.0.1:" + server.address().port;
  let browser;
  try {
    browser = await chromium.launch({ channel: "chrome" });
    const page = await (await browser.newContext()).newPage();
    await page.context().route("**/*", (route) => {
      const r = route.request();
      if (
        !r.url().startsWith(origin + "/") ||
        r.method() !== "GET" ||
        r.postData() !== null
      ) {
        unexpected.push(r.url());
        return route.abort();
      }
      return route.continue();
    });
    page.on("console", (m) => {
      if (!m.text().includes("Removing initializer"))
        console.log(m.text().slice(0, 200));
    });
    await page.goto(origin);
    await test(page, origin);
    assert.deepEqual(unexpected, []);
  } finally {
    await browser?.close();
    server.close();
  }
}
