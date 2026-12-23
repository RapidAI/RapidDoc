// Run from bindings/wasm with TEST_RELEASE=1 and RAPIDDOC_MODELS set.
import { withSite } from "../../../bindings/wasm/tests/site.mjs";
import { appendFileSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import assert from "node:assert/strict";

const [output, mode, cold = 5, warm = 10] = process.argv.slice(2);
assert.ok(["wasm", "webgpu"].includes(mode));
assert.equal(process.env.TEST_RELEASE, "1");
writeFileSync(output, "", { flag: "wx" });
const hashes = new Set();
for (let i = 0; i < cold; i++) {
  await withSite(async (page) => {
    const gpu = await page.evaluate(async () => !!(await navigator.gpu?.requestAdapter()));
    if (mode === "webgpu") assert.ok(gpu, "WebGPU adapter unavailable");
    for (let j = 0; j <= (i === 0 ? Number(warm) : 0); j++) {
      const result = await page.evaluate(async (mode) => {
        const bytes = new Uint8Array(await (await fetch("/mixed.pdf")).arrayBuffer());
        const start = performance.now();
        const { parsePdfPages } = await import("/index.js");
        const pages = [], calls = {};
        let first;
        for await (const page of parsePdfPages(bytes, {
          webgpu: mode === "webgpu" ? "/probe/gpu.bin" : undefined,
          onProgress({ stage, role }) {
            if (stage === "inference") calls[role] = (calls[role] ?? 0) + 1;
          },
        })) {
          first ??= performance.now() - start;
          pages.push([page.index, page.method, page.document.markdown]);
        }
        return { first, ms: performance.now() - start, pages, calls };
      }, mode);
      const { pages, ...times } = result;
      assert.ok(pages.length && pages.some((p) => p[2]?.length));
      const hash = createHash("sha256").update(JSON.stringify(pages)).digest("hex");
      hashes.add(hash);
      appendFileSync(output, JSON.stringify({
        browser: page.context().browser().version(), requested: mode,
        cold: j === 0, methods: pages.map((p) => p[1]), hash, ...times,
      }) + "\n");
    }
  }, undefined, true);
}
assert.equal(hashes.size, 1, "Inconsistent page results");
