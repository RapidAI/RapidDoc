// Run from bindings/wasm against the local HZKitty development site.
import { createRequire } from "node:module";
import { createServer } from "node:http";
import { createHash } from "node:crypto";
import { appendFileSync, createReadStream, readFileSync, writeFileSync } from "node:fs";
import { basename, resolve } from "node:path";
import assert from "node:assert/strict";

const { chromium } = createRequire(resolve("package.json"))("playwright-core");
const [output, repeats = "2"] = process.argv.slice(2);
const origin = "http://127.0.0.1:4321";
const pdf = resolve("../../demo/pdfs/示例1-论文模板.pdf");
const sha = bytes => createHash("sha256").update(bytes).digest("hex");
const input = sha(readFileSync(pdf));
assert.ok(Number.isSafeInteger(+repeats) && +repeats > 0);
writeFileSync(output, "", { flag: "wx" });

// Stream verified local weights into an isolated browser cache before timing.
const files = new Map();
const weights = createServer((req, res) => {
  if (req.headers.origin !== origin || !files.has(req.url)) return res.writeHead(404).end();
  res.writeHead(200, { "Access-Control-Allow-Origin": origin });
  createReadStream(files.get(req.url)).pipe(res);
});
const browser = await chromium.launch({ channel: "chrome" });
try {
  await new Promise(r => weights.listen(0, "127.0.0.1", r));
  const local = "http://127.0.0.1:" + weights.address().port;
  const page = await browser.newPage({ viewport: { width: 1920, height: 945 } });
  await page.context().route("**/*", route =>
    [local, origin].includes(new URL(route.request().url()).origin) ? route.continue() : route.abort());
  await page.goto(origin + "/playground/");
  await page.waitForFunction(() => document.body.dataset.ready === "workbench");
  const manifest = await page.evaluate(async () => (await import("/sdk/models.js")).default);
  for (const role of ["layout", "det", "rec", "formula"]) {
    const { filename, sha256 } = manifest[role];
    const dir = role === "formula" ? "target/models" : process.env.RAPIDDOC_MODELS;
    const path = resolve(dir, basename(filename));
    assert.equal(sha(readFileSync(path)), sha256);
    files.set("/" + sha256, path);
  }
  await page.evaluate(async ({ local, keys }) => {
    const cache = await caches.open("rapiddoc-ocr-v1");
    for (const key of keys) await cache.put("/.rapiddoc" + key, await fetch(local + key));
  }, { local, keys: [...files.keys()] });

  let reference;
  for (let i = 0; i < +repeats; i++) {
    const start = Date.now();
    await page.setInputFiles("#file", pdf);
    await page.waitForSelector("#cancel:visible");
    await page.waitForSelector("#cancel[hidden],dialog[open]", { state: "attached", timeout: 180000 });
    const wallMs = Date.now() - start;
    const run = await page.evaluate(() => ({
      status: document.querySelector("#state").innerText,
      timings: document.querySelector("#state").title,
      pages: document.querySelectorAll("#result section").length,
      math: document.querySelectorAll("#result math").length,
      rows: document.querySelectorAll("#result tr").length,
      dialog: document.querySelector("dialog[open]")?.innerText,
    }));
    assert.ok(!run.dialog, run.dialog);
    assert.deepEqual([run.pages, run.math, run.rows], [14, 5, 3]);
    assert.equal(run.timings.match(/webgpuRun [1-9]\d*ms/g)?.length, 14);
    assert.equal(run.timings.match(/ 页 ocr/g)?.length, 1);
    await page.click("#save");
    const download = page.waitForEvent("download");
    await page.getByRole("button", { name: "Markdown", exact: true }).last().click();
    const markdown = sha(readFileSync(await (await download).path()));
    reference ??= markdown;
    assert.equal(markdown, reference);
    const record = { browser: browser.version(), input, cold: i === 0, wallMs, markdown, ...run };
    appendFileSync(output, JSON.stringify(record) + "\n");
    console.log(run.status, wallMs, markdown);
  }
} finally {
  await browser.close();
  weights.close();
}
