import models from "/sdk/models.js";
import { runtime } from "/sdk/sessions.js";
const base = location.origin,
  report = () => {},
  data = { runs: [], hashes: [], io: [] };
let active;
function hook(type, name, fn) {
  const orig = type.prototype[name];
  type.prototype[name] = function (...args) {
    const start = performance.now();
    const res = orig.apply(this, args);
    if (active) fn(active, this, args, res, start);
    return res;
  };
}
// Separate outstanding queue work from mapping a staging buffer. This
// deliberately serializes execution and must not be used for baseline times.
if (mode === "fence") {
  let queue;
  hook(GPUQueue, "submit", (_, q) => (queue = q));
  const map = GPUBuffer.prototype.mapAsync;
  GPUBuffer.prototype.mapAsync = async function (...args) {
    if (!active || !queue) return map.apply(this, args);
    const row = active,
      start = performance.now();
    await queue.onSubmittedWorkDone();
    const ready = performance.now();
    await map.apply(this, args);
    row.maps.push([
      args[2] ?? this.size,
      ready - start,
      performance.now() - ready,
    ]);
  };
}
if (mode === "io") {
  hook(GPUQueue, "submit", (r) => r.submits++);
  hook(GPUQueue, "writeBuffer", (r, b, [, offset, src, off = 0, n]) =>
    r.writes.push(
      n == null
        ? src.byteLength - off * (src.BYTES_PER_ELEMENT || 1)
        : n * (src.BYTES_PER_ELEMENT || 1),
    ),
  );
  hook(
    GPUCommandEncoder,
    "copyBufferToBuffer",
    (r, b, [src, so, dst, doff, n]) => r.copies.push([src.usage, dst.usage, n]),
  );
  hook(GPUBuffer, "mapAsync", (r, b, [mode, off = 0, n], result, start) => {
    result.then(() =>
      r.maps.push([mode, n ?? b.size - off, performance.now() - start]),
    );
  });
}
async function hash(bytes) {
  return new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)).toHex();
}
async function bench(session, feeds) {
  if (!data.runs.length) {
    data.input = await hash(feeds.image.data);
    data.scale = Array.from(feeds.scale_factor.data);
    if (mode === "wasm")
      data.tensor = new Uint8Array(
        feeds.image.data.buffer,
        feeds.image.data.byteOffset,
        feeds.image.data.byteLength,
      ).toBase64();
  }
  if (mode === "io" || mode === "fence")
    active = { writes: [], copies: [], maps: [], submits: 0 };
  const t = performance.now();
  const out = await session.run(feeds);
  data.runs.push(performance.now() - t);
  if (active) data.io.push(active);
  active = null;
  data.hashes.push(
    await Promise.all(Object.values(out).map((v) => hash(v.data))),
  );
  if (mode === "ort" && data.runs.length === 4) session.endProfiling();
  return out;
}
try {
  const cache = await caches.open("rapiddoc-ocr-v1");
  await cache.put("/.rapiddoc/" + models.layout.sha256, await fetch("/model"));
  const { ort } = await runtime();
  data.model = models.layout.sha256;
  data.version = ort.env.versions.web;
  const engine =
    mode === "wasm"
      ? await openLayout(base, report, {
          ort,
          async create(bytes) {
            const session = await ort.InferenceSession.create(bytes, {
              executionProviders: ["wasm"],
            });
            data.threads = ort.env.wasm.numThreads;
            return {
              run: (f) => bench(session, f),
              release: () => session.release(),
            };
          },
        })
      : await gpuLayout();
  if (mode !== "wasm") {
    const gpu = await loadGpuRuntime();
    const info = gpu.env.webgpu.device?.adapterInfo;
    data.adapter = info && [info.vendor, info.architecture, info.description];
    data.version = gpu.env.versions.web;
  }
  const img = new Uint8Array(await (await fetch("/img")).arrayBuffer());
  data.pages = [];
  for (let i = 0; i < 4; i++)
    data.pages.push(
      await hash(
        new TextEncoder().encode(JSON.stringify(await engine.analyze(img))),
      ),
    );
  await engine.release();
  postMessage(data);
} catch (e) {
  postMessage(String(e) + e.stack);
}
