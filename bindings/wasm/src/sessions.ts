import type * as Ort from "onnxruntime-web";
import {
  failure,
  loadModel,
  type Report,
  type Role,
  type ImageTask,
  type Spec,
} from "./cache.js";

import type { Timing } from "./cache.js";
const url = (path: string) => new URL(path, import.meta.url).href;
const now = () => performance.now();

// Read the ModelProto.metadata_props character entry of the pinned,
// SHA-verified recognition model. ORT Web does not expose custom metadata.
export function dictionary(data: Uint8Array, formula = false) {
  const marker = new TextEncoder().encode("character");
  for (let i = data.length - marker.length - 2; i >= 2; i--) {
    if (
      data[i - 2] !== 10 ||
      data[i - 1] !== marker.length ||
      data[i + marker.length] !== 18 ||
      !marker.every((c, j) => data[i + j] === c)
    )
      continue;
    let n = 0;
    for (
      let j = i + marker.length + 1, shift = 0;
      j < data.length && shift <= 28;
      j++, shift += 7
    ) {
      n += (data[j] & 127) * 2 ** shift;
      if (data[j] < 128) {
        const end = j + 1 + n;
        if (end === data.length || (formula && data[end] === 114))
          return data.slice(j + 1, end);
        break;
      }
    }
  }
  throw failure("unsupported", "Missing model dictionary");
}
export async function runtime(dedicated = false) {
  const ort: typeof Ort = await import(url("ort/ort.wasm.min.mjs"));
  const models: Record<Role | "layout" | ImageTask | "table_head", Spec> = (await import(url("models.js")))
    .default;
  // Leave CPU capacity for concurrent page workers and region recognition.
  // Keep the main thread and non-isolated environments on the portable path.
  const canThread =
    typeof document === "undefined" &&
    globalThis.crossOriginIsolated &&
    typeof SharedArrayBuffer !== "undefined" &&
    typeof Worker !== "undefined";
  const cores = globalThis.navigator?.hardwareConcurrency || 1;
  // Dual page workers keep their smaller pools. Standalone recognition
  // benefits from six threads on high-core devices in the browser benchmarks.
  const limit = dedicated && cores >= 20 ? 6 : 4;
  ort.env.wasm.numThreads = canThread
    ? Math.max(1, Math.min(limit, Math.floor(cores / 3)))
    : 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = url("ort/");
  ort.env.logLevel = "error";
  return { ort, models };
}
export async function createSessions(dedicated = false) {
  const { ort, models } = await runtime(dedicated);
  const sessions = new Map<Role, Ort.InferenceSession>();
  let keys: Uint8Array | undefined;
  async function session(
    role: Role,
    base: string,
    report: Report,
    time: Timing,
  ) {
    const hit = sessions.get(role);
    if (hit) return hit;
    const start = now();
    const bytes = await loadModel(models[role], role, base, report);
    time.download += now() - start;
    const begin = now();
    if (role === "rec") keys = dictionary(bytes);
    report({ role, stage: "initialize", completed: 0, total: 1 });
    const value = await ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
      enableProfiling: false,
    });
    sessions.set(role, value);
    time.initialize += now() - begin;
    report({ role, stage: "initialize", completed: 1, total: 1 });
    return value;
  }
  return {
    async run(
      role: Role,
      shape: number[],
      input: Float32Array,
      base: string,
      report: Report,
      time: Timing,
      consume: (values: Float32Array, dims: readonly number[]) => void,
    ) {
      const current = await session(role, base, report, time);
      const tensor = new ort.Tensor("float32", input, shape);
      const start = now();
      try {
        const output = await current.run({ [current.inputNames[0]]: tensor });
        time.inference += now() - start;
        const result = output[current.outputNames[0]];
        try {
          if (result.type !== "float32")
            throw failure("unsupported", "Unexpected tensor type");
          report({ role, stage: "inference", completed: 1, total: 1 });
          // Borrow until dispose. The OCR runtime copies into its own heap.
          consume(result.data as Float32Array, result.dims);
        } finally {
          result.dispose();
        }
      } finally {
        tensor.dispose();
      }
    },
    get keys() {
      return keys;
    },
    async release() {
      for (const s of sessions.values()) await s.release();
      sessions.clear();
      keys = undefined;
    },
  };
}
