import { extname } from "node:path";
import { createServer } from "node:http";
import { chromium } from "playwright-core";
import {
  createReadStream,
  existsSync,
  mkdirSync,
  readFileSync,
  writeFileSync,
} from "node:fs";
import { pathToFileURL } from "node:url";
import { basename, resolve, sep } from "node:path";

import { freemem, homedir } from "node:os";
const root = resolve(process.env.SITE_DIST || "../../../hzkitty-web/dist");
const mode = process.argv[2] || "ort";
const benchmark = mode === "stock" || mode === "tuned";
const clocks = benchmark && process.env.LAYOUT_CLOCKS === "1";
const verify = benchmark && process.env.LAYOUT_DIGEST === "1";
if (verify && clocks) throw Error("Run digest checks separately from timing");
if (
  !benchmark &&
  !["base", "ort", "io", "fence", "wasm", "paper", "graph"].includes(mode)
)
  throw Error(
    "Expected base, ort, io, fence, wasm, paper, graph, stock or tuned",
  );
mkdirSync("target", { recursive: true });
const src = readFileSync(root + "/assets/document-worker.js", "utf8");
const chunk = src
  .slice(0, src.indexOf("const report ="))
  .replace(
    'executionProviders: ["webgpu"],',
    'executionProviders: ["webgpu"], enableProfiling: mode==="ort",',
  )
  .replace(
    "const output = await session.run(feeds);",
    "const output = await bench(session,feeds);",
  );
// Fail closed if the website build changes its layout session wrapper.
if (
  !src.includes("const report =") ||
  !chunk.includes("enableProfiling: mode") ||
  !chunk.includes("await bench(")
)
  throw Error("Unsupported document-worker.js");

const modelsDir =
  process.env.RAPID_MODELS_DIR || homedir() + "/.cache/rapid_doc/models";
const fixtures = new Map();
if (mode === "paper" || benchmark) {
  const { default: models } = await import(
    pathToFileURL(resolve(root, "sdk/models.js"))
  );
  for (const model of Object.values(models)) {
    const path = [
      modelsDir,
      "target/models",
      resolve(root, "../.local-sdk/target/models"),
    ]
      .map((dir) => resolve(dir, basename(model.url)))
      .find(existsSync);
    if (path) fixtures.set("/fixture/" + model.sha256, path);
  }
}
const originalBridge =
  mode === "stock"
    ? readFileSync(
        resolve(
          root,
          "../.local-sdk/node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.mjs",
        ),
      )
    : undefined;
const server = createServer((req, res) => {
  const url = new URL(req.url, "http://localhost").pathname;
  const path = resolve(
    root,
    "." + url + (url.endsWith("/") ? "index.html" : ""),
  );
  res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
  if (verify && (url === "/assets/document-worker.js" || url === "/sdk/sessions.js")) {
    // Hash before ORT disposes the output buffers. Never time these runs.
    const layout = url.startsWith("/assets/");
    const source = layout ? src : readFileSync(path, "utf8");
    const marker = layout ? "return output;" : "const result = output[value.outputNames[0]];";
    if (source.split(marker).length !== 2) throw Error("Unexpected output site " + url);
    res.setHeader("Content-Type", "text/javascript");
    return res.end(source.replace(marker, `
      console.info("tensor", ${layout ? '"layout"' : "role"},
        (await Promise.all(Object.values(output).map(async t =>
          new Uint8Array(await crypto.subtle.digest("SHA-256", t.data)).toHex()
        ))).join(","));
      ${marker}`));
  }
  if (clocks && url === "/assets/document-worker.js") {
    res.setHeader("Content-Type", "text/javascript");
    return res.end(
      src.replace(
        "gpuRunMs = performance.now() - t;",
        '$& console.info("layout-clock",Date.now(),Math.round(gpuRunMs));',
      ),
    );
  }
  if (mode === "stock" && url === "/gpu/ort-wasm-simd-threaded.asyncify.mjs") {
    res.setHeader("Content-Type", "text/javascript");
    return res.end(originalBridge);
  }
  if (mode === "paper" && url === "/assets/document-worker.js") {
    res.setHeader("Content-Type", "text/javascript");
    return res.end(
      "let count=0;" +
        src
          .replace(
            'executionProviders: ["webgpu"],',
            'executionProviders: ["webgpu"],enableProfiling:true,',
          )
          .replace(
            "gpuRunMs = performance.now() - t;",
            "gpuRunMs = performance.now()-t;if(++count===14)session.endProfiling();",
          ),
    );
  }
  res.setHeader("Cross-Origin-Opener-Policy", "same-origin");

  res.setHeader(
    "Content-Type",
    {
      ".html": "text/html",
      ".css": "text/css",
      ".js": "text/javascript",
      ".mjs": "text/javascript",
      ".wasm": "application/wasm",
    }[extname(path)] || "application/octet-stream",
  );
  if (url === "/") {
    res.setHeader("Content-Type", "text/html");
    return res.end("<html></html>");
  }
  // Use the production worker URL so device-specific layout kernels run
  // under the same conditions as in the full PDF benchmark.
  if (!benchmark && url === "/assets/document-worker.js")
    return res.end(
      "const mode=" +
        JSON.stringify(mode) +
        ";\n" +
        chunk +
        readFileSync(
          mode === "graph"
            ? "tests/layout-profile/graph.mjs"
            : "tests/layout-profile/worker.mjs",
          "utf8",
        ),
    );
  const file =
    fixtures.get(url) ??
    (url === "/model"
      ? resolve(modelsDir, "pp_doclayoutv4.onnx")
      : url === "/img"
        ? resolve(process.argv[3] || "tests/layout/columns.png")
        : path.startsWith(root + sep)
          ? path
          : null);
  if (!file || !existsSync(file)) return res.writeHead(404).end();
  createReadStream(file).pipe(res);
});

const browser = await chromium.launch({ channel: "chrome" });
try {
  await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
  const p = await browser.newPage({ viewport: { width: 1920, height: 945 } });
  const log = [];
  p.on("console", (m) => log.push(m.text()));
  const origin = "http://127.0.0.1:" + server.address().port;
  if (mode === "paper" || benchmark) {
    await p.goto(origin + "/playground/");
    await p.waitForFunction(() => !!document.body.dataset.ready);
    await p.evaluate(
      async (paths) => {
        const cache = await caches.open("rapiddoc-ocr-v1");
        for (const path of paths)
          await cache.put(
            "/.rapiddoc/" + path.split("/").pop(),
            await fetch(path),
          );
      },
      [...fixtures.keys()],
    );
    for (let round = 0; round < (benchmark && !verify ? 2 : 1); round++) {
      let low = freemem();
      const timer = setInterval(() => {
        low = Math.min(low, freemem());
      }, 300);
      timer.unref();
      await p.setInputFiles("#file", "../../demo/pdfs/示例1-论文模板.pdf");
      await p.waitForSelector("#cancel:visible");
      await p.waitForSelector("#cancel[hidden]", {
        state: "attached",
        timeout: 180000,
      });
      clearInterval(timer);
      const times = await p.locator("#state").getAttribute("title");
      if (verify) {
        const rows = log.filter(x => x.startsWith("tensor "));
        if (rows.filter(x => /^tensor layout ([a-f0-9]{64},){5}[a-f0-9]{64}$/.test(x)).length !== 14 ||
            !["det", "rec"].every(role => rows.some(x => x.startsWith("tensor " + role + " "))) ||
            !times.includes("webgpu/webgpu"))
          throw Error("Incomplete WebGPU layout or OCR output");
        writeFileSync("target/" + mode + ".tensors", rows.join("\n"));
        continue;
      }
      if (
        (times.match(/webgpuRun/g) || []).length !== 14 ||
        (!benchmark &&
          log.filter((x) => x.includes('"model_run"')).length !== 14)
      )
        throw Error(
          "Incomplete layout profile " +
            times.slice(0, 170) +
            log.slice(-2).join("").slice(0, 150),
        );
      const output = benchmark
        ? "target/p2-" + mode + round
        : "target/p0-paper";
      if (!benchmark) writeFileSync(output + ".log", log.join("\n"));
      const status = await p.locator("#state").innerText();
      if (clocks) {
        const samples = log.filter((line) => line.startsWith("layout-clock "));
        if (samples.length !== 14) throw Error("Missing layout timestamps");
        writeFileSync(output + ".clock", samples.join("\n"));
        log.length = 0;
      }
      if (benchmark)
        console.log(
          mode,
          status,
          "minimum available MiB",
          Math.round(low / 1048576),
        );
      writeFileSync(output + ".txt", benchmark ? status + "\n" + times : times);
      if (benchmark && !round) continue;
      await p.click("#save");
      const [dl] = await Promise.all([
        p.waitForEvent("download"),
        p.getByRole("button", { name: "Markdown", exact: true }).last().click(),
      ]);
      await dl.saveAs(output + ".md");
    }
  } else {
    await p.goto(origin + "/");
    const result = await p.evaluate(
      () =>
        new Promise((ok, bad) => {
          const w = new Worker("/assets/document-worker.js", {
            type: "module",
          });
          w.onmessage = (e) => ok(e.data);
          w.onerror = (e) => bad(e.message);
          setTimeout(() => bad("timeout"), 90000);
        }),
    );
    if (typeof result === "string") throw Error(result);
    if (mode === "graph") {
      console.log("Verified WebGPU graph", result.sha256);
    } else {
      result.chrome = browser.version();
      if (result.tensor) {
        writeFileSync(
          "target/p0-f32.bin",
          Buffer.from(result.tensor, "base64"),
        );
        delete result.tensor;
      }
      writeFileSync("target/p0-" + mode + ".json", JSON.stringify(result));
      writeFileSync("target/p0-" + mode + ".log", log.join("\n"));
      console.log(mode, result.runs, result.adapter || result.threads);
    }
  }
} finally {
  await browser.close();
  server.close();
}
