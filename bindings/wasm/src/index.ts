import type { OfficeDocument } from "./bridge.js";
export type { OfficeDocument } from "./bridge.js";

import type { Progress, Report } from "./cache.js";
import type { OcrDocument } from "./ocr-engine.js";
export type { Progress, OcrDocument };
export { clearModelCache } from "./cache.js";
export type WebDocument = OfficeDocument | OcrDocument;
type Job = {
  report?: Report;
  id: number;
  input: File | Uint8Array;
  resolve: (doc: WebDocument) => void;
  reject: (error: unknown) => void;
  cleanup: () => void;
};
type Reply =
  | { id: number; progress: Progress }
  | { id: number; doc: WebDocument }
  | { id: number; error: { message: string; code: string }; fatal: boolean };

export function createEngine(options: { modelBaseUrl?: string; webgpu?: string } = {}) {
  const base = new URL(options.modelBaseUrl ?? "./models/", import.meta.url);
  if (!base.pathname.endsWith("/")) base.pathname += "/";
  const queue: Job[] = [];
  let worker: Worker | undefined;
  let active: Job | undefined;
  let disposed = false;
  let nextId = 0;
  function reset() {
    worker?.terminate();
    worker = undefined;
  }
  function finish(job: Job, doc?: WebDocument, error?: unknown) {
    if (job !== active) return;
    job.cleanup();
    active = undefined;
    if (doc) job.resolve(doc);
    else job.reject(error);
    queueMicrotask(pump);
  }
  function start() {
    const instance = new Worker(new URL("./worker.js", import.meta.url), {
      type: "module",
    });
    instance.onmessage = ({ data }: MessageEvent<Reply>) => {
      if (instance !== worker || active?.id !== data.id) return;
      if ("progress" in data) {
        active.report?.(data.progress);
        return;
      }
      if ("error" in data) {
        if (data.fatal) reset();
        finish(
          active,
          undefined,
          Object.assign(new Error(data.error.message), {
            code: data.error.code,
          }),
        );
      } else finish(active, data.doc);
    };
    instance.onerror = instance.onmessageerror = () => {
      if (instance !== worker || !active) return;
      reset();
      finish(
        active,
        undefined,
        Object.assign(new Error("RapidDoc Worker failed"), {
          code: "runtime_error",
        }),
      );
    };
    return instance;
  }
  function pump() {
    if (disposed || active || queue.length === 0) return;
    const job = queue.shift()!;
    active = job;
    try {
      worker ??= start();
      const { id, input } = job;
      worker.postMessage(
        { id, input, base: base.href, webgpu: options.webgpu },
        input instanceof Uint8Array ? [input.buffer as ArrayBuffer] : [],
      );
    } catch (error) {
      reset();
      finish(job, undefined, error);
    }
  }
  return {
    capabilities: () =>
      ({
        doc: true,
        xls: true,
        ppt: true,
        docx: true,
        xlsx: true,
        pptx: true,
        png: true,
        jpeg: true,
      }) as const,
    parse(
      input: File | Uint8Array,
      options: { signal?: AbortSignal; onProgress?: Report } = {},
    ): Promise<WebDocument> {
      return new Promise((resolve, reject) => {
        if (disposed) throw new DOMException("Disposed", "InvalidStateError");
        const signal = options.signal;
        signal?.throwIfAborted();
        const job: Job = {
          id: ++nextId,
          report: options.onProgress,
          input: input instanceof Uint8Array ? new Uint8Array(input) : input,
          resolve,
          reject,
          cleanup: () => signal?.removeEventListener("abort", abort),
        };
        function abort() {
          if (active === job) {
            reset();
            finish(job, undefined, signal?.reason);
          } else {
            const i = queue.indexOf(job);
            if (i >= 0) queue.splice(i, 1);
            job.cleanup();
            reject(signal?.reason);
          }
        }
        signal?.addEventListener("abort", abort, { once: true });
        queue.push(job);
        pump();
      });
    },
    dispose() {
      disposed = true;
      reset();
      const error = new DOMException("Disposed", "AbortError");
      if (active) finish(active, undefined, error);
      for (const job of queue.splice(0)) {
        job.cleanup();
        job.reject(error);
      }
    },
  };
}

export interface PdfPage {
  index: number;
  method: "ocr" | "txt";
  layout: {
    width: number;
    height: number;
    turns: number;
    regions: Array<{
      label: string;
      order: number;
      coordinate: number[];
      score: number;
      polygon_points: number[][] | null;
    }>;
  };
  document: {
    markdown: string;
    middle_json: unknown[];
    content_list_json: unknown[];
    assets: Map<string, Uint8Array>;
  };
}

/** Experimental page iterator. Zero-based, exclusive end. A dedicated worker
 * owns all PDF handles and model sessions until completion, abort or break. */
export async function* parsePdfPages(
  input: File | Uint8Array,
  options: {
    webgpu?: string;
    /** Opt in to region models. Omission preserves native PDF tables only. */
    regions?: {
      table?: boolean;
      formula?: boolean;
      /** Try PDF glyphs for inline and display formulas, with visual fallback for risky results. */
      formulaPdfFastpath?: boolean;
      /** Pure RapidFormula-PDF mode without loading the visual fallback model. */
      formulaPdfOnly?: boolean;
      seal?: boolean;
    };
    /** Opt in to cross-page output after full iteration. Assets remain on each page. */
    onDocument?: (document: Omit<PdfPage["document"], "assets">) => void;
    first?: number;
    last?: number;
    signal?: AbortSignal;
    modelBaseUrl?: string;
    onProgress?: Report;
  } = {},
): AsyncGenerator<PdfPage, void> {
  options.signal?.throwIfAborted();
  if ((input instanceof Uint8Array ? input.length : input.size) > 64_000_000)
    throw Object.assign(Error("PDF exceeds input budget"), {
      code: "resource_limit",
    });
  const url = new URL(options.modelBaseUrl ?? "./models/", import.meta.url);
  if (!url.pathname.endsWith("/")) url.pathname += "/";
  const bytes =
    input instanceof Uint8Array
      ? input
      : new Uint8Array(await input.arrayBuffer());
  const { inspectPages } = await import(
    new URL("./pdf/inspect.mjs", import.meta.url).href
  );
  for await (const page of inspectPages(bytes, {
    ...options,
    modelBaseUrl: url.href,
  }))
    yield page;
}

export type TableToken = { bbox: [number, number, number, number]; text: string };
export type PdfFormulaInput = {
  nodes: unknown[];
  bmps: Uint8Array;
  /** Retain usable output when no visual fallback is available. */
  pdfOnly?: boolean;
};
export type PdfFormulaResult = {
  latex: string;
  ok: boolean;
  min_conf: number;
  mean_conf: number;
  reason: string;
};
export type ImageResults = {
  orientation: { rotation_degrees: number; score: number; margin: number };
  table: { tokens: string[]; cell_bboxes: number[][]; logic_points: number[][]; values?: string[]; html?: string; complete?: boolean };
  seal: { points: [number, number][]; score: number }[];
  formula: string[];
  formula_pdf: PdfFormulaResult;
};
type ImageOptions = {
  signal?: AbortSignal;
  modelBaseUrl?: string;
  onProgress?: Report;
  tableTokens?: TableToken[];
  pdfFormula?: PdfFormulaInput;
};
type ImageArgs<T extends keyof ImageResults, Extra = unknown> =
  "formula_pdf" extends T
    ? [options: ImageOptions & Extra & { pdfFormula: PdfFormulaInput }]
    : [options?: ImageOptions & Extra];

/** Reuse one model for consecutive crops. Dispose when the document finishes. */
export function createImageAnalyzer(config: { webgpu?: string } = {}) {
  let idle: Worker | undefined;
  let disposed = false;
  function dispose() {
    idle?.terminate();
    idle = undefined;
    disposed = true;
  }

  async function analyzeImage<T extends keyof ImageResults>(
    input: File | Uint8Array,
    task: T,
    ...args: ImageArgs<T>
  ): Promise<ImageResults[T]> {
    const options: ImageOptions = args[0] ?? {};
    const { signal, onProgress, pdfFormula } = options;
    signal?.throwIfAborted();
    if (task === "formula_pdf" &&
        (!Array.isArray(pdfFormula?.nodes) || !(pdfFormula.bmps instanceof Uint8Array))) {
      throw new TypeError("formula_pdf requires pdfFormula.nodes and pdfFormula.bmps");
    }
    if ((input instanceof Uint8Array ? input.length : input.size) > 32_000_000)
      throw Object.assign(Error("PNG exceeds input budget"), {
        code: "resource_limit",
      });
    const base = new URL(options.modelBaseUrl ?? "./models/", import.meta.url);
    if (!base.pathname.endsWith("/")) base.pathname += "/";
    if (disposed)
      throw new DOMException("Analyzer disposed", "InvalidStateError");
    const worker =
      idle ??
      new Worker(new URL("./extras-worker.mjs", import.meta.url), {
        type: "module",
      });
    idle = undefined;
    let reusable = false;
    let abort: () => void = () => {};
    try {
      return await new Promise<ImageResults[T]>((resolve, reject) => {
        abort = () => reject(signal?.reason);
        signal?.addEventListener("abort", abort, { once: true });
        worker.onerror = worker.onmessageerror = () =>
          reject(Error("Image worker failed"));
        worker.onmessage = ({ data }) => {
          if (data.progress) {
            try {
              onProgress?.(data.progress);
            } catch (e) {
              reject(e);
            }
          } else if (data.error)
            reject(Object.assign(Error(data.error.message), data.error));
          else {
            reusable = true;
            resolve(data.result);
          }
        };
        worker.postMessage({
          input,
          task,
          base: base.href,
          webgpu: config.webgpu,
          tableTokens: options.tableTokens,
          pdfFormula: options.pdfFormula,
        });
      });
    } finally {
      signal?.removeEventListener("abort", abort);
      worker.onmessage = worker.onerror = worker.onmessageerror = null;
      if (reusable && !disposed && !idle) idle = worker;
      else worker.terminate();
    }
  }

  return { analyzeImage, dispose };
}
/** Standalone PNG inference. The worker is released on exit. */
export async function analyzeImage<T extends keyof ImageResults>(
  input: File | Uint8Array,
  task: T,
  ...args: ImageArgs<T, { webgpu?: string }>
): Promise<ImageResults[T]> {
  const analyzer = createImageAnalyzer({ webgpu: args[0]?.webgpu });
  try {
    return await analyzer.analyzeImage(input, task, ...args);
  } finally {
    analyzer.dispose();
  }
}
