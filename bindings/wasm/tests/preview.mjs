import { chromium, firefox, webkit, devices } from "playwright-core";
import { createServer } from "node:https";
import { createHash, X509Certificate } from "node:crypto";
import {
  readFileSync,
  writeFileSync,
  mkdtempSync,
  existsSync,
  unlinkSync,
} from "node:fs";
import { join, resolve } from "node:path";
import { execFileSync } from "node:child_process";
import { gzipSync, brotliCompressSync, constants } from "node:zlib";
import assert from "node:assert/strict";
const json = (path) => JSON.parse(readFileSync(path, "utf8"));
const current = json(
  process.env.TEST_DEV ? "target/dev-pack.json" : "target/release-pack.json",
);
const root = join(current.dir, "dist");
const manifest = json(join(current.dir, "package.json"));
assert.equal(current.version, json("package.json").version);
const files = new Set(
  manifest.files.filter((f) => f.startsWith("dist/")).map((f) => f.slice(5)),
);
const tmp = mkdtempSync(resolve("target/https-"));
const crt = join(tmp, "test.crt"),
  key = join(tmp, "test.key");
const openssl =
  process.env.OPENSSL ?? "C:/Program Files/Git/usr/bin/openssl.exe";
execFileSync(
  openssl,
  [
    "req",
    "-x509",
    "-newkey",
    "rsa:2048",
    "-nodes",
    "-days",
    "1",
    "-keyout",
    key,
    "-out",
    crt,
    "-subj",
    "/CN=127.0.0.1",
    "-addext",
    "subjectAltName=IP:127.0.0.1",
  ],
  { stdio: "pipe" },
);
const tls = { cert: readFileSync(crt), key: readFileSync(key) };
unlinkSync(key);
const pin = createHash("sha256")
  .update(
    new X509Certificate(tls.cert).publicKey.export({
      format: "der",
      type: "spki",
    }),
  )
  .digest("base64");
const calls = [],
  blocked = [];
let active = "a",
  origin,
  modelOrigin;
const serve = async (fn) => {
  const server = createServer(tls, (req, res) => {
    try {
      const path = req.url;
      if (req.method !== "GET" || req.headers["content-length"]) {
        blocked.push(path);
        return res.writeHead(403).end();
      }
      calls.push(path);
      if (path === "/favicon.ico") return res.writeHead(204).end();
      fn(req, res, path);
    } catch (e) {
      console.error(e.message);
      res.writeHead(500).end();
    }
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  return [server, "https://127.0.0.1:" + server.address().port];
};
const [models, modelHost] = await serve((req, res, path) => {
  if (!/^\/(pp_doclayoutv4|PP-OCRv6_(?:det|rec)_small)\.onnx$/.test(path))
    return res.writeHead(404).end();
  if (req.headers.origin !== origin) return res.writeHead(403).end();
  const file =
    (path.includes("doclayout") && process.env.RAPIDDOC_LAYOUT) ||
    join(process.env.RAPIDDOC_MODELS ?? "target/models", path.slice(1));
  const data = readFileSync(file);
  res
    .writeHead(200, {
      "Content-Length": data.length,
      "Access-Control-Allow-Origin": origin,
      Vary: "Origin",
      "Cross-Origin-Resource-Policy": "cross-origin",
    })
    .end(data);
});
modelOrigin = modelHost;
const [web, host] = await serve((req, res, path) => {
  const headers = {
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
    "Cache-Control": "no-store",
  };
  if (path === "/")
    return res
      .writeHead(200, { ...headers, "Content-Type": "text/html" })
      .end(
        '<!doctype html><input type="file"><script type="module">import * as api from "/' +
          active +
          '/index.js";window.sdk=api;window.revision="' +
          active +
          '"</script>',
      );
  const name = path.slice(3);
  if (!/^\/[ab]\//.test(path) || !files.has(name))
    return res.writeHead(404).end();
  res
    .writeHead(200, {
      ...headers,
      "Content-Type": name.endsWith(".wasm")
        ? "application/wasm"
        : "text/javascript",
      "Cache-Control": "public,max-age=31536000,immutable",
    })
    .end(readFileSync(join(root, name)));
});
origin = host;
const platform = process.argv[2] ?? "chrome";
let browser;
const log = {
  platform,
  version: current.version,
  integrity: current.integrity,
};
try {
  const browserType =
    platform === "firefox"
      ? firefox
      : platform === "webkit"
        ? webkit
        : chromium;
  browser = await browserType.launch(
    browserType === chromium
      ? {
          channel: "chrome",
          args: ["--ignore-certificate-errors-spki-list=" + pin],
        }
      : { executablePath: process.env.BROWSER_EXE },
  );
  log.browser = browser.version();
  const context = await browser.newContext({
    ...(platform === "mobile" ? devices["Pixel 7"] : {}),
    ignoreHTTPSErrors: browserType !== chromium,
  });
  const page = await context.newPage();
  page.setDefaultTimeout(30000);
  page.on("request", (r) => {
    if (![origin, modelOrigin].includes(new URL(r.url()).origin))
      blocked.push(r.url());
  });
  page.on("requestfailed", (r) => console.error(r.url(), r.failure()));
  page.on("pageerror", (e) => console.error(e.message));
  const mime = [];
  page.on("response", (r) => {
    if (r.url().endsWith(".wasm")) mime.push(r.headers()["content-type"]);
  });
  async function visit(revision) {
    active = revision;
    await page.goto(origin);
    await page.waitForFunction(() => !!window.sdk);
    assert.equal(await page.evaluate(() => window.revision), revision);
  }
  await visit("a");
  assert(!calls.some((p) => /wasm$|onnx$/.test(p)));
  log.initial = [...calls];
  log.features = await page.evaluate(() => ({
    isolated: crossOriginIsolated,
    threads: typeof SharedArrayBuffer !== "undefined",
    webgpu: !!navigator.gpu,
  }));
  const choose = (path) => page.locator("input").setInputFiles(path);
  await page.evaluate((base) => {
    window.engine = window.sdk.createEngine({ modelBaseUrl: base });
  }, modelOrigin);
  async function sample(path, n) {
    await choose(path);
    return page.evaluate(async (n) => {
      const times = [];
      let markdown;
      for (let i = 0; i < n; i++) {
        const before = performance.now();
        const d = await engine.parse(document.querySelector("input").files[0]);
        times.push(Math.round((performance.now() - before) * 10) / 10);
        if (!d.markdown || (i && d.markdown !== markdown))
          throw Error("Repeat mismatch");
        markdown = d.markdown;
      }
      return { ms: times, characters: markdown.length };
    }, n);
  }
  log.office = await sample("../../demo/docx/equations.docx", 5);
  assert(!calls.some((p) => p.endsWith(".onnx")));
  log.ocr = await sample("tests/ocr/mixed.png", 5);
  assert.equal(calls.filter((p) => p.endsWith(".onnx")).length, 2);
  log.retry = await page.evaluate(async () => {
    const controller = new AbortController();
    const file = document.querySelector("input").files[0];
    const code = await engine
      .parse(file, {
        signal: controller.signal,
        onProgress: () => controller.abort(),
      })
      .then(
        () => "ok",
        (e) => e.name,
      );
    const stages = [];
    const result = await engine.parse(file, {
      onProgress: (p) => stages.push(p.stage),
    });
    engine.dispose();
    return {
      code,
      hits: stages.filter((s) => s === "cache").length,
      ok: result.markdown.includes("RapidDoc"),
    };
  });
  assert.equal(log.retry.code, "AbortError");
  assert(log.retry.ok);
  if (platform === "webkit" && log.retry.hits === 0) {
    assert.equal(calls.filter((p) => p.endsWith(".onnx")).length, 4);
    log.cacheFallback = "online redownload";
  } else assert.equal(log.retry.hits, 2);
  if (platform === "chrome") {
    await choose("tests/pdf/mixed.pdf");
    log.pdf = await page.evaluate(async (base) => {
      const ms = [];
      let last = performance.now();
      for await (const p of sdk.parsePdfPages(
        document.querySelector("input").files[0],
        { modelBaseUrl: base },
      )) {
        const now = performance.now();
        if (!p.document.markdown.includes("RapidDoc")) throw Error("PDF parse");
        ms.push(Math.round(now - last));
        last = now;
      }
      return ms;
    }, modelOrigin);
    assert.equal(log.pdf.length, 2);
    const cdp = await browser.newBrowserCDPSession();
    const { processInfo } = await cdp.send("SystemInfo.getProcessInfo");
    const ids = processInfo
      .filter((p) => p.type === "renderer")
      .map((p) => p.id);
    assert(ids.length);
    log.rendererPeakMiB = Number(
      execFileSync(
        "powershell.exe",
        [
          "-NoProfile",
          "-Command",
          "[int]((Get-Process -Id " +
            ids.join(",") +
            " -ErrorAction SilentlyContinue | Measure-Object PeakWorkingSet64 -Maximum).Maximum / 1MB)",
        ],
        { encoding: "utf8" },
      ),
    );
    assert(log.rendererPeakMiB > 0);
  }
  await visit("b");
  assert(calls.includes("/b/index.js"));
  await visit("a");
  assert.equal(calls.filter((p) => p === "/a/index.js").length, 1);
  assert.deepEqual(blocked, []);
  assert(mime.length && mime.every((x) => x === "application/wasm"));
  log.rollback = true;
  log.wasmResponses = mime.length;
  console.log(log);
  writeFileSync(
    "target/preview-" + platform + ".json",
    JSON.stringify(log, null, 2),
  );
} finally {
  await browser?.close();
  web.close();
  models.close();
}
if (platform === "chrome") {
  const sizes = {};
  for (const name of files) {
    if (name.endsWith(".d.ts")) continue;
    const b = readFileSync(join(root, name));
    sizes[name] = [
      b.length,
      gzipSync(b, { level: 9 }).length,
      brotliCompressSync(b, { params: { [constants.BROTLI_PARAM_QUALITY]: 5 } })
        .length,
    ];
  }
  writeFileSync("target/release-sizes.json", JSON.stringify(sizes, null, 2));
}
