import { runtime, dictionary } from "./sessions.js";
import { loadModel } from "./cache.js";
import factory from "./layout.js";
export async function openLayout(
  base,
  report = () => {},
  backend,
  dedicated = false,
) {
  const { ort: cpu, models } = await runtime(dedicated);
  const wasm = await factory();
  const bytes = await loadModel(models.layout, "layout", base, report);
  const keys = dictionary(bytes);
  const ort = backend?.ort ?? cpu;
  const session = backend
    ? await backend.create(bytes, models.layout.sha256)
    : await ort.InferenceSession.create(bytes, {
        executionProviders: ["wasm"],
        enableProfiling: false,
      });
  function put(id, data) {
    const ptr = wasm._reserve(id, data.length) >>> 0;
    if (!ptr && data.length) throw Error("Layout budget exceeded");
    wasm.HEAPU8.set(
      new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
      ptr,
    );
  }
  function step(id) {
    const ptr = wasm._run_layout(id) >>> 0;
    const value = JSON.parse(
      new TextDecoder().decode(
        wasm.HEAPU8.subarray(ptr, ptr + wasm._result_len()),
      ),
    );
    if (value.error) throw Error(value.error);
    return value;
  }
  return {
    exportPage(png, request) {
      try {
        put(6, png);
        put(
          8,
          new TextEncoder().encode(
            JSON.stringify({ ...request, geos: "static" }),
          ),
        );
        const result = step(3);
        result.assets = new Map(
          result.assets.map((a) => [
            a.name,
            wasm.HEAPU8.slice(a.ptr, a.ptr + a.len),
          ]),
        );
        return result;
      } finally {
        wasm._release_page();
      }
    },
    geometry: () => step(2),
    release: () => session.release(),
    async analyze(png) {
      let feeds = {},
        out = {};
      try {
        put(6, png);
        put(7, keys);
        const { ptr, width, height } = step(0);
        feeds.image = new ort.Tensor(
          "float32",
          new Float32Array(wasm.HEAPU8.buffer, ptr, 3 * 800 * 800),
          [1, 3, 800, 800],
        );
        feeds.im_shape = new ort.Tensor(
          "float32",
          Float32Array.of(800, 800),
          [1, 2],
        );
        feeds.scale_factor = new ort.Tensor(
          "float32",
          Float32Array.of(800 / height, 800 / width),
          [1, 2],
        );
        out = await session.run(feeds);
        const q = out.fetch_name_2.dims[1];
        const shapes = [
          [out.fetch_name_0.dims[0], 10],
          [1],
          [1, q],
          [1, q, q],
          [1, q, q],
          [1, 5],
        ];
        for (let i = 0; i < 6; i++) {
          const t = out["fetch_name_" + i];
          if (
            t.type !== (i === 1 ? "int32" : i === 2 ? "int64" : "float32") ||
            t.dims.join() !== shapes[i].join()
          )
            throw Error(
              "Unexpected layout tensor " + i + " " + t.type + " " + t.dims,
            );
          put(i, t.data);
        }
        return { ...step(1), width, height, shapes };
      } finally {
        for (const t of [...Object.values(feeds), ...Object.values(out)])
          t.dispose();
        wasm._release_page();
      }
    },
  };
}
