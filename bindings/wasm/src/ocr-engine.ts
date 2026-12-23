import { createSessions } from "./sessions.js";
import { failure, type Timing, type Role, type Report } from "./cache.js";
interface Runtime {
  HEAPU8: Uint8Array;
  _ocr_reserve(kind: number, length: number): number;
  _ocr_step(stage: number, a: number, b: number): number;
  _ocr_length(): number;
  _ocr_release(): void;
}
export interface Line {
  text: string;
  confidence: number;
  detection_score: number;
  points: [number, number][];
}
interface Page {
  lines: Line[];
  width: number;
  height: number;
}
export interface OcrDocument {
  metadata: { format: "image"; width: number; height: number; timings: Timing };
  markdown: string;
  source_page_count: 1;
  middle_json: { lines: Line[] };
  content_list_json: Line[];
  assets: Map<string, Uint8Array>;
  diagnostics: string[];
}
interface Tensor {
  role: Role;
  ptr: number;
  len: number;
  shape: number[];
}
export async function openOcr(dedicated = false, webgpu?: string) {
  const factory = (await import(new URL("./ocr.js", import.meta.url).href))
    .default;
  const wasm: Runtime = await factory();
  const sessions = await createSessions(dedicated, webgpu);
  const decoder = new TextDecoder();
  let dictionaryReady = false;
  function put(data: Uint8Array | Float32Array) {
    const ptr =
      wasm._ocr_reserve(Number(data instanceof Float32Array), data.length) >>>
      0;
    if (!ptr) throw failure("resource_limit", "OCR buffer limit");
    wasm.HEAPU8.set(
      new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
      ptr,
    );
  }
  function step(stage: number, a = 0, b = 0): Page | Tensor {
    const ptr = wasm._ocr_step(stage, a, b) >>> 0;
    const result = JSON.parse(
      decoder.decode(wasm.HEAPU8.subarray(ptr, ptr + wasm._ocr_length())),
    );
    if (result?.error) throw failure(result.error.code, result.error.message);
    return result;
  }
  return async (
    bytes: Uint8Array,
    base: string,
    report: Report,
  ): Promise<OcrDocument> => {
    const timings: Timing = {
      download: 0,
      initialize: 0,
      preprocess: 0,
      inference: 0,
      postprocess: 0,
    };
    try {
      const prepare = performance.now();
      put(bytes);
      let state = step(0);
      timings.preprocess += performance.now() - prepare;
      while ("role" in state) {
        const { role, ptr, len, shape } = state;
        const tensor = new Float32Array(wasm.HEAPU8.buffer, ptr, len);
        let steps = 0,
          classes = 0;
        await sessions.run(
          role,
          shape,
          tensor,
          base,
          report,
          timings,
          (values, dims) => {
            const post = performance.now();
            if (
              (role === "det"
                ? dims.length !== 4 || dims[1] !== 1
                : dims.length !== 3) ||
              dims[0] !== shape[0]
            )
              throw failure("unsupported", "Unexpected OCR shape");
            if (role === "rec" && !dictionaryReady) {
              put(sessions.keys!);
              step(3);
              dictionaryReady = true;
            }
            put(values);
            steps = dims[dims.length - 2];
            classes = dims[dims.length - 1];
            timings.postprocess += performance.now() - post;
          },
        );
        const post = performance.now();
        const detectStage = timings.providers?.det === "webgpu" ? 5 : 1;
        state = step(role === "det" ? detectStage : 2, steps, classes);
        timings.postprocess += performance.now() - post;
      }
      const { lines, width, height } = state;
      return {
        metadata: { format: "image", width, height, timings },
        markdown: lines.map((line) => line.text).join("\n"),
        middle_json: { lines },
        content_list_json: lines,
        source_page_count: 1,
        assets: new Map(),
        diagnostics: [],
      };
    } finally {
      wasm._ocr_release();
    }
  };
}
