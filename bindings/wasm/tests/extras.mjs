import { withSite } from "./site.mjs";
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
const cases = JSON.parse(readFileSync("tests/extras.json"));
await withSite(async (page) => {
  const requests = [];
  page.on("request", (r) => {
    if (r.url().endsWith(".onnx")) requests.push(new URL(r.url()).pathname);
  });
  const errors = await page.evaluate(async () => {
    const { analyzeImage } = await import("/index.js");
    const ctl = new AbortController();
    const cancelled = analyzeImage(new Uint8Array([1]), "orientation", {
      signal: ctl.signal,
    }).catch((e) => e.name);
    ctl.abort();
    const invalid = await analyzeImage(new Uint8Array([1]), "table").catch(
      (e) => e.code,
    );
    return [await cancelled, invalid];
  });
  assert.deepEqual(errors, ["AbortError", "invalid_input"]);
  assert.deepEqual(requests, []);
  for (const task of process.argv.length > 2
    ? process.argv.slice(2)
    : ["orientation", "seal", "table", "formula"]) {
    const { file, expected } = cases[task];
    await page.locator("input").setInputFiles(file);
    const result = await page.evaluate(async (task) => {
      const { analyzeImage } = await import("/index.js");
      return analyzeImage(document.querySelector("input").files[0], task);
    }, task);
    assert.deepEqual(requests.splice(0), [
      "/models/" + cases[task].model.filename,
      ...(task === "table" ? ["/models/" + cases.table.head.filename] : []),
    ]);
    let score = 0,
      pixels = 0;
    function check(a, b, path) {
      if (typeof b === "object") {
        assert.deepEqual(Object.keys(a), Object.keys(b), path);
        for (const key of Object.keys(b))
          check(a[key], b[key], path + "." + key);
      } else if (typeof b === "number" && path.includes("cell_bboxes"))
        pixels = Math.max(pixels, Math.abs(a - b));
      else if (typeof b === "number" && /score|margin|confidence/.test(path))
        score = Math.max(score, Math.abs(a - b));
      else assert.equal(a, b, path);
    }
    check(result, expected, task);
    if (task === "table") {
      const repeat = await page.evaluate(async () => {
        const { analyzeImage } = await import("/index.js");
        return analyzeImage(document.querySelector("input").files[0], "table");
      });
      assert.deepEqual(repeat, result);
      const retry = await page.evaluate(async () => {
        const { createImageAnalyzer } = await import("/index.js");
        const analyzer = createImageAnalyzer();
        const file = document.querySelector("input").files[0];
        try {
          let runs = 0;
          const onProgress = p => { if (p.stage === "inference") runs++; };
          const incomplete = await analyzer.analyzeImage(file, "table", { tableTokens: [], onProgress });
          if (incomplete.complete !== false) throw Error("Expected incomplete table");
          const second = await analyzer.analyzeImage(file, "table", { onProgress });
          if (runs !== 2) throw Error("Table inference was skipped");
          return second;
        } finally {
          analyzer.dispose();
        }
      });
      assert.deepEqual(retry, result);
      assert.deepEqual(requests.splice(0), []);
    }
    console.log(task, { pixels, score });
    assert.ok(score < 0.001 && pixels < 0.1);
  }
  await page.locator("input").setInputFiles(cases.orientation.file);
  await page.evaluate(async () => {
    const { createImageAnalyzer, clearModelCache } = await import("/index.js");
    await clearModelCache();
    let starts = 0;
    const opts = {
      onProgress(p) {
        if (p.stage === "initialize" && p.completed === 0) starts++;
      },
    };
    const analyzer = createImageAnalyzer();
    const input = document.querySelector("input").files[0];
    try {
      const first = await analyzer.analyzeImage(input, "orientation", opts);
      const second = await analyzer.analyzeImage(input, "orientation", opts);
      if (starts !== 1) throw Error("Unexpected initializations " + starts);
      if (JSON.stringify(first) !== JSON.stringify(second))
        throw Error("Repeated inference changed the result");
    } finally {
      analyzer.dispose();
    }
    const error = await analyzer
      .analyzeImage(input, "orientation")
      .catch((e) => e.name);
    if (error !== "InvalidStateError")
      throw Error("Disposed analyzer accepted work");
  });
  assert.deepEqual(requests, ["/models/" + cases.orientation.model.filename]);
});
