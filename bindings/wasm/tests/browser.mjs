import { chromium } from "playwright-core";
import { readFile, readdir } from "node:fs/promises";
import { createServer } from "node:http";
import { createHash } from "node:crypto";
import { once } from "node:events";
import assert from "node:assert/strict";
import { join } from "node:path";

const dir = process.argv[2] || "dist";
const cases = [];
for (const name of await readdir("tests/expected")) {
  const ref = JSON.parse(await readFile(join("tests/expected", name), "utf8"));
  const input = await readFile(join("../..", ref.input));
  assert.equal(createHash("sha256").update(input).digest("hex"), ref.sha256);
  cases.push({ ...ref, bytes: input });
}
let failNextWorker = false;
const server = createServer(async (req, res) => {
  try {
    const path = req.url;
    if (path === "/worker.js" && failNextWorker) {
      failNextWorker = false;
      return res
        .writeHead(200, { "Content-Type": "text/javascript" })
        .end('throw Error("test worker crash")');
    }
    if (path === "/site")
      return res
        .writeHead(200, { "Content-Type": "text/html; charset=utf-8" })
        .end(await readFile("tests/site/index.html"));
    if (path === "/")
      return res
        .writeHead(200, { "Content-Type": "text/html" })
        .end("<!doctype html><title>RapidDoc</title>");
    if (/^\/sample\d+$/.test(path))
      return res.end(cases[Number(path.slice(7))].bytes);
    if (!/^\/(web\/)?[a-z_-]+\.(js|wasm)$/.test(path))
      return res.writeHead(404).end();
    const bytes = await readFile(join(dir, path.slice(1)));
    res
      .writeHead(200, {
        "Content-Type": path.endsWith(".wasm")
          ? "application/wasm"
          : "text/javascript",
      })
      .end(bytes);
  } catch {
    res.writeHead(404).end();
  }
});
server.listen(0, "127.0.0.1");
await once(server, "listening");
const origin = "http://127.0.0.1:" + server.address().port;
let browser;
try {
  browser = await chromium.launch({ channel: "chrome" });
  const page = await browser.newPage();
  page.on("console", (m) => console.log(m.text().slice(0, 180)));
  const unexpected = [];
  await page.context().route("**/*", (r) => {
    if (new URL(r.request().url()).origin === origin) return r.continue();
    unexpected.push(r.request().url());
    return r.abort();
  });
  await page.goto(origin);
  await page.evaluate(async () => {
    const wasm = await import("/web/rapiddoc_web.js");
    await wasm.default();
    if (wasm.pairwise(new Float64Array([1, 2, 3])) !== 6)
      throw Error("web core");
    window.engine = (await import("/index.js")).createEngine();
  });
  for (const [i, ref] of cases.entries()) {
    const result = await page.evaluate(async (i) => {
      const bytes = new Uint8Array(
        await (await fetch("/sample" + i)).arrayBuffer(),
      );
      const { assets, ...document } = await window.engine.parse(bytes);
      const hashes = {};
      for (const [name, value] of assets)
        hashes[name] = Array.from(
          new Uint8Array(await crypto.subtle.digest("SHA-256", value)),
          (x) => x.toString(16).padStart(2, "0"),
        ).join("");
      return { document, assets: hashes };
    }, i);
    console.log(
      ref.input,
      result.document.source_page_count,
      Object.keys(result.assets).length,
    );
    assert.deepEqual(result.document, { ...ref.document, metadata: { format: "office" } });
    assert.deepEqual(result.assets, ref.assets);
    for (const [, asset] of result.document.markdown.matchAll(
      /!\[[^\]]*\]\(images\/([^)]+)\)/g,
    )) {
      assert.ok(
        Object.hasOwn(result.assets, asset),
        "Missing attachment " + asset,
      );
    }
  }
  failNextWorker = true;
  const recovered = await page.evaluate(async () => {
    const engine = (await import("/index.js")).createEngine();
    const bytes = new Uint8Array(await (await fetch("/sample0")).arrayBuffer());
    const crash = engine.parse(bytes).then(
      () => "unexpected",
      (e) => e.code,
    );
    const later = engine.parse(bytes);
    const state = [await crash, (await later).source_page_count];
    engine.dispose();
    return state;
  });
  assert.deepEqual(recovered, [
    "runtime_error",
    cases[0].document.source_page_count,
  ]);
  const checks = await page.evaluate(async () => {
    const engine = window.engine;
    const bytes = new Uint8Array(await (await fetch("/sample0")).arrayBuffer());
    const len = bytes.length;
    const status = (p) =>
      p.then(
        () => "ok",
        (e) => (typeof e.code === "string" ? e.code : e.name),
      );
    const a = new AbortController(),
      b = new AbortController();
    const jobs = [
      status(engine.parse(bytes, { signal: a.signal })),
      status(engine.parse(bytes, { signal: b.signal })),
      status(engine.parse(bytes)),
    ];
    b.abort();
    a.abort();
    const queue = await Promise.all(jobs);
    if (bytes.byteLength !== len) throw Error("Detached input");
    const tooLarge = new Uint8Array(22);
    tooLarge.set([80, 75, 5, 6]);
    new DataView(tooLarge.buffer).setUint32(12, 33554433, true);
    const errors = [];
    for (const data of [
      new Uint8Array(),
      new TextEncoder().encode("invalid format"),
      bytes.slice(0, 20),
      tooLarge,
      bytes,
    ])
      errors.push(await status(engine.parse(data)));
    const last = status(engine.parse(bytes));
    engine.dispose();
    engine.dispose();
    return {
      queue,
      errors,
      after: [await last, await status(engine.parse(bytes))],
    };
  });
  console.log(checks);
  assert.deepEqual(checks.errors, [
    "ok",
    "malformed",
    "malformed",
    "resource_limit",
    "ok",
  ]);
  assert.deepEqual(checks.queue, ["AbortError", "AbortError", "ok"]);
  assert.deepEqual(checks.after, ["AbortError", "InvalidStateError"]);
  await page.goto(origin + "/site");
  for (const ref of cases) {
    await page.locator("input").setInputFiles(join("../..", ref.input));
    await page.getByText("解析完成", { exact: true }).waitFor({timeout:120000});
    assert.equal(
      await page.locator("pre").textContent(),
      ref.document.markdown,
    );
    const download = page.waitForEvent("download");
    await page.locator("button").click();
    const file = await download;
    assert.equal(
      await readFile(await file.path(), "utf8"),
      ref.document.markdown,
    );
    await file.delete();
  }
  assert.deepEqual(unexpected, []);
  console.log("Local file, preview and export OK", cases.length);
} finally {
  await browser?.close();
  server.close();
}
