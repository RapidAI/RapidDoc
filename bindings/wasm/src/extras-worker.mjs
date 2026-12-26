import create from "./extras.js";
import { gpuGraph } from "./gpu-graphs.js";
import { loadGpuRuntime, runtime, dictionary, onnxMetadata } from "./sessions.js";
import { loadModel, failure } from "./cache.js";

async function tableStructure(ort, mod, canvas, models, base, report, put, read, gpu) {
  const open = async (spec) => {
    const bytes = await loadModel(spec, "table", base, report);
    report({ role: "table", stage: "initialize", completed: 0, total: 1 });
    // LynxTSR uses f64 for its grid ranges. WebGPU supports the
    // equivalent f32 scalar constants and casts for this pinned splitter.
    const graph = gpu && spec === models.table ? gpuGraph("splitter", bytes, spec.sha256) : bytes;
    const session = await ort.InferenceSession.create(graph, {
      executionProviders: [gpu ? "webgpu" : "wasm"],
      graphOptimizationLevel: gpu ? "all" : "disabled",
    });
    report({ role: "table", stage: "initialize", completed: 1, total: 1 });
    return session;
  };

  cached.session ??= await open(models.table);
  const input = new ort.Tensor(
    "uint8",
    mod.HEAPU8.slice(canvas.address, canvas.address + canvas.size),
    canvas.shape,
  );
  let features, boxes, output;
  try {
    features = await cached.session.run({ canvas: input });
    const cuts = new Float32Array(244 * 2 + 64);
    for (const [i, size] of [244, 244, 64].entries()) {
      const v = features["fetch_name_" + i];
      if (v.type !== "float32" || v.dims.join() !== "1," + size)
        throw failure("unsupported", "Unexpected LynxTSR splitter output");
      cuts.set(v.data, i * 244);
    }
    put(2, cuts);
    const grid = read(mod._split());
    if (!grid.skip) {
      cached.head ??= await open(models.table_head);
      boxes = new ort.Tensor(
        "float32",
        new Float32Array(mod.HEAPU8.buffer, grid.address, grid.size).slice(),
        grid.shape,
      );
      output = await cached.head.run({
        f0: features.fetch_name_3,
        f1: features.fetch_name_4,
        boxes,
      });
      if (output.cell.dims.join() !== grid.shape.join() ||
          output.row.dims.join() !== String(grid.shape[0]) ||
          output.cell.type !== "float32" || output.row.type !== "float32")
        throw failure("unsupported", "Unexpected LynxTSR head output");
      put(2, output.cell.data);
      put(3, output.row.data);
    }
    report({ role: "table", stage: "inference", completed: 1, total: 1 });
    return read(mod._decode(1, 0, 0));
  } finally {
    for (const result of [output, features])
      for (const value of Object.values(result ?? {})) value.dispose();
    boxes?.dispose();
    input.dispose();
  }
}

// Keep the autoregressive loop on CPU. Executing each token on WebGPU
// forces hundreds of CPU/GPU synchronizations for longer expressions.
async function openFormula(ort, cpu, bytes, hash) {
  const encoder = await ort.InferenceSession.create(gpuGraph("encoder", bytes, hash), {
    executionProviders: ["webgpu"],
  });
  let decoder;
  try {
    decoder = await cpu.InferenceSession.create(gpuGraph("decoder", bytes, hash), {
      executionProviders: ["wasm"],
    });
  } catch (error) {
    await encoder.release();
    throw error;
  }
  return {
    inputNames: encoder.inputNames,
    outputNames: decoder.outputNames,
    release: () => Promise.all([encoder.release(), decoder.release()]),
    async run(feeds) {
      const features = await encoder.run(feeds);
      const inputs = {};
      try {
        for (const [k, v] of Object.entries(features))
          inputs[k] = new cpu.Tensor(v.type, v.data, v.dims);
        return await decoder.run(inputs);
      } finally {
        for (const t of Object.values(inputs)) t.dispose();
        for (const t of Object.values(features)) t.dispose();
      }
    },
  };
}

async function clearSession() {
  const old = cached;
  cached = undefined;
  await Promise.allSettled([old?.session?.release(), old?.head?.release()]);
}

const PDF_FORMULA_OUTPUTS = [
  "arc_logits",
  "rel_logits",
  "kind_logits",
  "font_cmd_logits",
  "env_logits",
  "sym_logits",
  "slot_use_logits",
];

// Keep RapidFormula-PDF cached independently so hybrid fallback never thrashes sessions.
let cachedPdfFormula;
async function recognizePdfFormula(cpu, mod, models, base, pdfFormula, report, put, read) {
  if (!cachedPdfFormula || cachedPdfFormula.base !== base) {
    if (cachedPdfFormula) {
      await cachedPdfFormula.session.release().catch(() => {});
      cachedPdfFormula = undefined;
    }
    const bytes = await loadModel(models.formula_pdf, "formula_pdf", base, report);
    const config_json = onnxMetadata(bytes, "config_json");
    const vocab_json = onnxMetadata(bytes, "vocab_json");
    report({ role: "formula_pdf", stage: "initialize", completed: 0, total: 1 });
    const session = await cpu.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
    });
    cachedPdfFormula = { base, session, config_json, vocab_json };
    report({ role: "formula_pdf", stage: "initialize", completed: 1, total: 1 });
  }
  const { session, config_json, vocab_json } = cachedPdfFormula;
  const bmps = pdfFormula.bmps instanceof Uint8Array
    ? pdfFormula.bmps
    : new Uint8Array(pdfFormula.bmps);
  put(0, bmps);
  put(1, new TextEncoder().encode(JSON.stringify({
    nodes: pdfFormula.nodes,
    config_json,
    vocab_json,
  })));
  const prepared = read(mod._prepare(4));
  if (prepared.skip) {
    return {
      latex: "",
      ok: false,
      min_conf: 0,
      mean_conf: 0,
      reason: prepared.reason ?? "skipped",
    };
  }
  const { seq_len, bmp_size } = prepared;
  const feeds = {};
  let outputs;
  try {
    feeds.char_ids = new cpu.Tensor(
      "int64",
      new BigInt64Array(mod.HEAPU8.buffer, prepared.char_ids.address, prepared.char_ids.size).slice(),
      [1, seq_len],
    );
    feeds.node_feats = new cpu.Tensor(
      "float32",
      new Float32Array(mod.HEAPU8.buffer, prepared.node_feats.address, prepared.node_feats.size).slice(),
      [1, seq_len, 28],
    );
    feeds.glyph_bmps = new cpu.Tensor(
      "float32",
      new Float32Array(mod.HEAPU8.buffer, prepared.glyph_bmps.address, prepared.glyph_bmps.size).slice(),
      [1, seq_len, bmp_size, bmp_size],
    );
    feeds.pair_feats = new cpu.Tensor(
      "float32",
      new Float32Array(mod.HEAPU8.buffer, prepared.pair_feats.address, prepared.pair_feats.size).slice(),
      [1, seq_len, seq_len, 16],
    );
    const mask = new Uint8Array(seq_len);
    mask.fill(1);
    feeds.valid_mask = new cpu.Tensor("bool", mask, [1, seq_len]);

    outputs = await session.run(feeds);
    report({ role: "formula_pdf", stage: "inference", completed: 1, total: 1 });

    let totalLen = 0;
    for (const name of PDF_FORMULA_OUTPUTS) {
      const t = outputs[name];
      if (!t || t.type !== "float32") {
        throw failure("unsupported", "Unexpected RapidFormula-PDF output: " + name);
      }
      totalLen += t.data.length;
    }
    const packed = new Float32Array(totalLen);
    const info = { pdf_only: pdfFormula.pdfOnly === true };
    let offset = 0;
    for (const name of PDF_FORMULA_OUTPUTS) {
      const t = outputs[name];
      packed.set(t.data, offset);
      info[name] = { offset, len: t.data.length, last: t.dims.at(-1) };
      offset += t.data.length;
    }
    put(2, packed);
    put(1, new TextEncoder().encode(JSON.stringify(info)));
    return read(mod._decode(4, seq_len, pdfFormula.nodes.length));
  } finally {
    for (const t of Object.values(feeds)) t.dispose();
    for (const t of Object.values(outputs ?? {})) t.dispose();
  }
}

// One worker serves serial crops of the same task and model source.
let cached, moduleInstance;
async function analyze({ input, task, base, tableTokens, pdfFormula }, gpu) {
  const kind = ["orientation", "table", "seal", "formula", "formula_pdf"].indexOf(task);
  if (kind < 0) throw failure("unsupported", "Unknown image task");
  const mod = moduleInstance ??= await create();
  const put = (slot, v) => {
    const address = mod._reserve(slot, v.length);
    if (!address) throw failure("resource_limit", "Tensor exceeds budget");
    new v.constructor(mod.HEAPU8.buffer, address, v.length).set(v);
  };
  const read = (ptr) => {
    const result = JSON.parse(
      new TextDecoder().decode(mod.HEAPU8.subarray(ptr, ptr + mod._length())),
    );
    if (result.error) throw failure("invalid_input", result.error);
    return result;
  };
  let tensor, outputs;
  try {
    if (task === "formula_pdf") {
      const { ort: cpu, models } = await runtime(true);
      const report = (progress) => postMessage({ progress: { ...progress, provider: "wasm" } });
      return await recognizePdfFormula(cpu, mod, models, base, pdfFormula, report, put, read);
    }
    const png = input instanceof Uint8Array ? input : new Uint8Array(await input.arrayBuffer());
    put(0, png);
    const prepared = read(mod._prepare(kind));
    const { address, size, shape } = prepared;
    const { ort: cpu, models } = await runtime(true);
    if (cached && (cached.task !== task || cached.base !== base || cached.gpu !== gpu))
      await clearSession();
    const ort = gpu ? await loadGpuRuntime(gpu) : cpu;
    const provider = gpu ? (task === "formula" ? "webgpu+wasm" : "webgpu") : "wasm";
    const report = (progress) => postMessage({ progress: { ...progress, provider } });
    if (task === "table") {
      cached ??= { task, base, gpu };
      if (tableTokens) put(1, new TextEncoder().encode(JSON.stringify(tableTokens)));
      return await tableStructure(ort, mod, prepared, models, base, report, put, read, gpu);
    }
    if (!cached) {
      const bytes = await loadModel(models[task], task, base, report);
      const keys =
        task === "seal" ? null : dictionary(bytes, task === "formula").slice();
      report({ role: task, stage: "initialize", completed: 0, total: 1 });
      const session = gpu
        ? await openFormula(ort, cpu, bytes, models.formula.sha256)
        : await cpu.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
      cached = { task, base, session, keys, gpu };
      report({ role: task, stage: "initialize", completed: 1, total: 1 });
    }
    const { session, keys } = cached;
    if (keys) put(1, keys);
    tensor = new ort.Tensor(
      "float32",
      new Float32Array(mod.HEAPU8.buffer, address, size),
      shape,
    );
    outputs = await session.run({ [session.inputNames[0]]: tensor });
    report({ role: task, stage: "inference", completed: 1, total: 1 });
    const first = outputs[session.outputNames[0]];
    if (first.type !== (task === "formula" ? "int64" : "float32"))
      throw failure("unsupported", "Unexpected output type");
    put(task === "formula" ? 4 : 2, first.data);
    return read(mod._decode(kind, first.dims.at(-1), first.dims.at(-2)));
  } finally {
    for (const output of Object.values(outputs ?? {})) output.dispose();
    tensor?.dispose();
    mod._release();
  }
}
const disabled = new Set();
async function dispatch(data) {
  const { task, webgpu } = data;
  if (webgpu && navigator.gpu && (task === "formula" || task === "table") && !disabled.has(task)) {
    let ort;
    try {
      ort = await loadGpuRuntime(webgpu);
      return await analyze(data, webgpu);
    } catch (error) {
      if (error.name === "AbortError" ||
          ["invalid_input", "resource_limit", "download_failed", "integrity_failed"].includes(error.code))
        throw error;
      disabled.add(task);
      await clearSession();
      console.warn(task, "WebGPU failed, retrying on WASM", error.message);
    } finally {
      if (ort) delete ort.env.wasm.wasmBinary;
    }
  }
  return analyze(data);
}
onmessage = ({ data }) =>
  dispatch(data).then(
    (result) => postMessage({ result }),
    (e) =>
      postMessage({
        error: { code: e.code ?? "runtime_error", message: String(e) },
      }),
  );
