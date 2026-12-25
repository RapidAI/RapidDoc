import { gpuGraph } from "./gpu-graphs.js";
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
export function onnxMetadata(data: Uint8Array, key: string): string {
  const marker = new TextEncoder().encode(key);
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
        if (end <= data.length && (end === data.length || data[end] === 114))
          return new TextDecoder().decode(data.subarray(j + 1, end));
        break;
      }
    }
  }
  throw failure("unsupported", "Missing model metadata: " + key);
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
// The site hosts the matching ORT module beside its gzipped GPU binary.
// Both layout and OCR use this instance, independent of the CPU ORT runtime.
let gpuRuntime: Promise<typeof Ort> | undefined;
export function loadGpuRuntime(binary: string) {
  return gpuRuntime ??= (async () => {
    const base = new URL("./", new URL(binary, location.href));
    const [ort, response]: [typeof Ort, Response] = await Promise.all([
      import(new URL("ort.webgpu.min.mjs", base).href), fetch(binary),
    ]);
    if (!response.ok || !response.body) throw Error("GPU runtime HTTP " + response.status);
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = base.href;
    ort.env.wasm.wasmBinary = await new Response(
      response.body.pipeThrough(new DecompressionStream("gzip")),
    ).arrayBuffer();
    ort.env.logLevel = "error";
    return ort;
  })().catch(error => {
    gpuRuntime = undefined;
    throw error;
  });
}

export async function createSessions(dedicated = false, webgpu?: string) {
  const { ort, models } = await runtime(dedicated);
  type Session = { runtime: typeof Ort; value: Ort.InferenceSession };
  const sessions = new Map<Role, Session>();
  const disabled = new Set<Role>();
  let keys: Uint8Array | undefined;
  function fallback(role: Role, error: unknown) {
    if ((error as Error)?.name === "AbortError") throw error;
    disabled.add(role);
    console.warn("OCR", role, "WebGPU failed, retrying on WASM", (error as Error)?.message);
  }
  async function session(role: Role, base: string, report: Report, time: Timing) {
    const hit = sessions.get(role);
    if (hit) return hit;
    const start = now();
    const bytes = await loadModel(models[role], role, base, report);
    time.download += now() - start;
    const begin = now();
    if (role === "rec") keys = dictionary(bytes);
    report({ role, stage: "initialize", completed: 0, total: 1 });
    let result: Session | undefined;
    if (webgpu && !disabled.has(role) && "gpu" in navigator) {
      try {
        const runtime = await loadGpuRuntime(webgpu);
        try {
          const graph = role === "rec" ? gpuGraph("compact", bytes, models.rec.sha256) : bytes;
          const value = await runtime.InferenceSession.create(graph, { executionProviders: ["webgpu"] });
          result = { runtime, value };
        } finally {
          delete runtime.env.wasm.wasmBinary;
        }
      } catch (error) {
        fallback(role, error);
      }
    }
    result ??= { runtime: ort, value: await ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
    }) };
    sessions.set(role, result);
    time.initialize += now() - begin;
    report({ role, stage: "initialize", completed: 1, total: 1 });
    return result;
  }
  return {
    async run(
      role: Role, shape: number[], input: Float32Array, base: string,
      report: Report, time: Timing,
      consume: (values: Float32Array, dims: readonly number[]) => void,
    ) {
      for (;;) {
        const { runtime, value } = await session(role, base, report, time);
        const tensor = new runtime.Tensor("float32", input, shape);
        const start = now();
        let output: Ort.InferenceSession.OnnxValueMapType;
        try {
          output = await value.run({ [value.inputNames[0]]: tensor });
          if (role === "rec" && runtime !== ort) {
            const { ids, scores } = output;
            if (ids?.type !== "float32" || scores?.type !== "float32" ||
                ids.dims.length !== 2 || ids.dims.join() !== scores.dims.join() ||
                ids.dims[0] !== shape[0]) {
              for (const result of Object.values(output)) result.dispose();
              throw Error("Invalid compact CTC output");
            }
          }
        } catch (error) {
          if (runtime === ort) throw error;
          sessions.delete(role);
          await value.release().catch(() => {});
          fallback(role, error);
          continue;
        } finally {
          time.inference += now() - start;
          tensor.dispose();
        }
        const result = output[value.outputNames[0]];
        try {
          if (role === "rec" && runtime !== ort) {
            const { ids, scores } = output;
            const data = new Float32Array(ids.size * 2);
            data.set(ids.data as Float32Array);
            data.set(scores.data as Float32Array, ids.size);
            (time.providers ??= {})[role] = "webgpu";
            report({ role, stage: "inference", completed: 1, total: 1 });
            consume(data, [...ids.dims, 0]);
            return;
          }
          if (result.type !== "float32")
            throw failure("unsupported", "Unexpected tensor type");
          (time.providers ??= {})[role] = runtime === ort ? "wasm" : "webgpu";
          report({ role, stage: "inference", completed: 1, total: 1 });
          consume(result.data as Float32Array, result.dims);
          return;
        } finally {
          for (const tensor of Object.values(output)) tensor.dispose();
        }
      }
    },
    get keys() { return keys; },
    async release() {
      for (const s of sessions.values()) await s.value.release();
      sessions.clear();
      keys = undefined;
    },
  };
}
