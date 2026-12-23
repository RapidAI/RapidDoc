import { chromium } from "playwright-core";
import { readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { createHash } from "node:crypto";
import assert from "node:assert/strict";
const reference = JSON.parse(readFileSync("tests/ocr/reference.json"));
const models = process.env.RAPIDDOC_MODELS ?? "target/models";
let offline = false;
const requests = [],
  unexpected = [];
const server = createServer((req, res) => {
  const path = req.url;
  if (path === "/site")
    return res
      .writeHead(200, { "Content-Type": "text/html" })
      .end(readFileSync("tests/site/index.html"));
  if (path === "/")
    return res
      .writeHead(200, { "Content-Type": "text/html" })
      .end("<input type=file>");
  const model = /^\/models\/(PP-OCRv6_(?:det|rec)_small.onnx)$/.exec(path);
  if (model) requests.push(model[1]);
  if (model && offline) return res.writeHead(503).end();
  if (!model && !/^\/(ort\/)?[\w.-]+\.(m?js|wasm)$/.test(path))
    return res.writeHead(404).end();
  try {
    const data = readFileSync(model ? models + "/" + model[1] : "dist" + path);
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
  page.on("console", (m) => console.log(m.text().slice(0, 200)));
  await page.goto(origin);
  async function reset(clear = false) {
    await page.evaluate(async (clear) => {
      window.engine?.dispose();
      const api = await import("/index.js");
      if (clear) await api.clearModelCache();
      window.engine = api.createEngine();
    }, clear);
  }
  async function parse(name, cancel = false) {
    const path = "tests/ocr/" + name;
    assert.equal(
      createHash("sha256").update(readFileSync(path)).digest("hex"),
      reference[name].sha256,
    );
    await page.locator("input").setInputFiles(path);
    return page.evaluate(async (cancel) => {
      const stages = new Set();
      const controller = new AbortController();
      try {
        const result = await engine.parse(
          document.querySelector("input").files[0],
          {
            signal: controller.signal,
            onProgress: (p) => {
              stages.add(p.role + "-" + p.stage);
              if (cancel) controller.abort();
            },
          },
        );
        return {
          lines: result.content_list_json,
          time: result.metadata.timings,
          stages: [...stages],
        };
      } catch (e) {
        return {
          error: e.name === "AbortError" ? e.name : (e.code ?? "unknown"),
          message: e.message,
          stages: [...stages],
        };
      }
    }, cancel);
  }
  await reset();
  const results = {};
  for (const name of [
    "blank.png",
    "mixed.png",
    "rotate.png",
    "tilt.png",
    "repeated.png",
    "extreme.png",
  ]) {
    const r = (results[name] = await parse(name));
    console.log(
      name,
      r.error ?? r.lines.map((l) => l.text),
      r.message?.slice(0, 180) ?? r.stages,
    );
    writeFileSync("target/ocr-web.json", JSON.stringify(results, null, 2));
    assert.equal(r.error, reference[name].error);
  }
  assert.deepEqual(requests, [
    "PP-OCRv6_det_small.onnx",
    "PP-OCRv6_rec_small.onnx",
  ]);
  const warm = await parse("mixed.png");
  assert.deepEqual(warm.lines, results["mixed.png"].lines);
  assert.equal(warm.time.initialize + warm.time.download, 0);
  const jpeg = await page.evaluate(async () => {
    const image = await createImageBitmap(
      document.querySelector("input").files[0],
    );
    const canvas = new OffscreenCanvas(image.width, image.height);
    canvas.getContext("2d").drawImage(image, 0, 0);
    const blob = await canvas.convertToBlob({
      type: "image/jpeg",
      quality: 0.95,
    });
    return (await engine.parse(new Uint8Array(await blob.arrayBuffer())))
      .markdown;
  });
  assert.equal(jpeg, warm.lines.map((l) => l.text).join("\n"));
  offline = true;
  await reset();
  assert.equal((await parse("mixed.png", true)).error, "AbortError");
  const hit = await parse("mixed.png");
  assert.deepEqual(hit.lines, warm.lines);
  for (const role of ["det", "rec"])
    assert(hit.stages.includes(role + "-cache"));
  assert.equal(requests.length, 2);
  const site = await page.context().newPage();
  await site.goto(origin + "/site");
  await site.locator("input").setInputFiles("tests/ocr/mixed.png");
  await site.getByText("解析完成", { exact: true }).waitFor({ timeout: 10000 });
  assert.deepEqual(
    JSON.parse(await site.locator("textarea").inputValue()),
    warm.lines,
  );
  await site.close();
  await reset(true);
  assert.equal((await parse("mixed.png")).error, "download_failed");
  assert.deepEqual(unexpected, []);
  console.log("cache, cancellation, sessions and privacy OK");
  const ties = await page.evaluate(async () => {
    const wasm = await (await import("/ocr.js")).default();
    const ptr = wasm._ocr_step(4, 0, 0);
    return JSON.parse(
      new TextDecoder().decode(
        wasm.HEAPU8.subarray(ptr, ptr + wasm._ocr_length()),
      ),
    );
  });
  assert.deepEqual(ties, reference.ties);
  let maxScore = 0,
    maxConfidence = 0;
  for (const [name, { lines, time }] of Object.entries(results)) {
    const ref = reference[name];
    if (ref.error) continue;
    assert.deepEqual(
      lines.map((l) => l.text),
      ref.lines.map((l) => l.text),
    );
    assert.deepEqual(
      lines.map((l) => l.points),
      ref.boxes.map((b) => b.points),
    );
    for (const [i, l] of lines.entries()) {
      maxScore = Math.max(
        maxScore,
        Math.abs(l.detection_score - ref.boxes[i].score),
      );
      maxConfidence = Math.max(
        maxConfidence,
        Math.abs(l.confidence - ref.lines[i].confidence),
      );
    }
    for (const k of ["preprocess", "postprocess", "inference"])
      assert(time[k] > 0);
  }
  assert(maxScore <= 1e-5 && maxConfidence <= 1e-5);
  assert.deepEqual(results["blank.png"].stages, [
    "det-download",
    "det-initialize",
    "det-inference",
  ]);
  assert(results["mixed.png"].stages.includes("rec-initialize"));
  console.log({ maxScore, maxConfidence });
} finally {
  await browser?.close();
  server.close();
}
