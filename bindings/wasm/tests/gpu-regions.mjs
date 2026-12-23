import { withSite } from "./site.mjs";
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";

const cases = JSON.parse(readFileSync("tests/extras.json"));
await withSite(async page => {
  const available = await page.evaluate(async () => !!(await navigator.gpu?.requestAdapter()));
  for (const task of ["formula", "table", "ocr"]) {
    const file = task === "ocr" ? "tests/ocr/mixed.png" : cases[task].file;
    await page.locator("input").setInputFiles(file);
    const modes = [undefined, "/probe/missing.bin"];
    if (available) modes.push("/probe/gpu.bin");
    let baseline;
    for (const webgpu of modes) {
      const result = await page.evaluate(async ({ task, webgpu }) => {
        const sdk = await import("/index.js");
        const input = document.querySelector("input").files[0];
        if (task === "ocr") {
          const engine = sdk.createEngine({ webgpu });
          try {
            const doc = await engine.parse(input);
            return { text: doc.markdown, provider: doc.metadata.timings.providers.rec };
          } finally {
            engine.dispose();
          }
        }
        const analyzer = sdk.createImageAnalyzer({ webgpu });
        try {
          let provider;
          const onProgress = p => {
            if (p.stage === "inference") provider = p.provider;
          };
          const data = await analyzer.analyzeImage(input, task, { onProgress });
          return { text: task === "table" ? data.logic_points : data, provider };
        } finally {
          analyzer.dispose();
        }
      }, { task, webgpu });
      const expected = webgpu === "/probe/gpu.bin"
        ? task === "formula" ? "webgpu+wasm" : "webgpu" : "wasm";
      assert.equal(result.provider, expected);
      baseline ??= result.text;
      assert.deepEqual(result.text, baseline);
      console.log(task, webgpu, result.provider);
    }
  }
}, undefined, true);
