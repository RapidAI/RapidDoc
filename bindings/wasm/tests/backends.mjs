import { withSite } from "./site.mjs";
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
const { file, expected } = JSON.parse(
  readFileSync("tests/extras.json"),
).orientation;
// Test-only runtime probe. The SDK does not bundle the GPU runtime or select it by default.
for (const mode of ["fallback", "threads", "webgpu"]) {
  await withSite(
    async (page) => {
      await page.locator("input").setInputFiles(file);
      const result = await page.evaluate(async (mode) => {
        const { default: create } = await import("/extras.js");
        const mod = await create();
        const input = new Uint8Array(
          await document.querySelector("input").files[0].arrayBuffer(),
        );
        const ptr = mod._reserve(0, input.length);
        mod.HEAPU8.set(input, ptr);
        const p = mod._prepare(0);
        const { address, shape, size } = JSON.parse(
          new TextDecoder().decode(mod.HEAPU8.slice(p, p + mod._length())),
        );
        const { runtime } = await import("/sessions.js");
        const { loadModel } = await import("/cache.js");
        const { models, ort: cpu } = await runtime();
        const bytes = await loadModel(
          models.orientation,
          "orientation",
          location.origin + "/models/",
          () => {},
        );
        const gpu =
          mode === "webgpu" && !!(await navigator.gpu?.requestAdapter());
        const ort = gpu ? await import("/probe/ort.webgpu.min.mjs") : cpu;
        const threads = mode !== "webgpu" && crossOriginIsolated ? 2 : 1;
        ort.env.wasm.numThreads = threads;
        if (gpu) ort.env.wasm.wasmPaths = location.origin + "/probe/";
        const session = await ort.InferenceSession.create(bytes, {
          executionProviders: [gpu ? "webgpu" : "wasm"],
          ...(gpu ? { preferredOutputLocation: "gpu-buffer" } : {}),
        });
        const x = new ort.Tensor(
          "float32",
          new Float32Array(mod.HEAPU8.buffer, address, size),
          shape,
        );
        const out = (await session.run({ [session.inputNames[0]]: x }))[
          session.outputNames[0]
        ];
        const where = out.location;
        const scores = Array.from(await out.getData());
        out.dispose();
        x.dispose();
        await session.release();
        mod._release();
        return { gpu, where, threads: ort.env.wasm.numThreads, scores };
      }, mode);
      console.log(mode, result);
      assert.equal(result.threads, mode === "threads" ? 2 : 1);
      if (result.gpu) assert.equal(result.where, "gpu-buffer");
      assert.equal(
        result.scores.indexOf(Math.max(...result.scores)) * 90,
        expected.rotation_degrees,
      );
      assert.ok(Math.abs(Math.max(...result.scores) - expected.score) < 0.001);
    },
    undefined,
    mode !== "fallback",
  );
}
