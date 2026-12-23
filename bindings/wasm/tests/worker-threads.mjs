import assert from "node:assert/strict";
import { withSite } from "./site.mjs";

const probe = `
import { runtime } from "./sessions.js";
const { ort } = await runtime();
const threads = ort.env.wasm.numThreads;
await runtime(true);
postMessage({ isolated: self.crossOriginIsolated, threads, dedicated: ort.env.wasm.numThreads,
  cores: navigator.hardwareConcurrency });
`;
for (const isolated of [false, true]) {
  await withSite(
    async (page) => {
      const result = await page.evaluate(async () => {
        const { runtime } = await import("/sessions.js");
        const { ort } = await runtime();
        const worker = new Worker("/run.js", { type: "module" });
        try {
          const info = await new Promise((resolve, reject) => {
            worker.onmessage = ({ data }) => resolve(data);
            worker.onerror = (event) => reject(new Error(event.message));
          });
          return { ...info, main: ort.env.wasm.numThreads };
        } finally {
          worker.terminate();
        }
      });
      assert.equal(result.main, 1);
      assert.equal(result.isolated, isolated);
      const expected = Math.min(4, Math.max(1, Math.floor(result.cores / 3)));
      assert.equal(result.threads, isolated ? expected : 1);
      assert.equal(
        result.dedicated,
        isolated && result.cores >= 20 ? 6 : result.threads,
      );
      console.log(result);
    },
    probe,
    isolated,
  );
}
