import create from "./extras.js";
import { runtime, dictionary } from "./sessions.js";
import { loadModel, failure } from "./cache.js";

async function tableStructure(ort, mod, canvas, models, base, report, put, read) {
  const open = async (spec) => {
    const bytes = await loadModel(spec, "table", base, report);
    report({ role: "table", stage: "initialize", completed: 0, total: 1 });
    const session = await ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "disabled",
    });
    report({ role: "table", stage: "initialize", completed: 1, total: 1 });
    return session;
  };
  if (!cached) cached = { task: "table", base };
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

// One worker serves serial crops of the same task and model source.
let cached;
async function analyze({ input, task, base, tableTokens }) {
  const kind = ["orientation", "table", "seal", "formula"].indexOf(task);
  if (kind < 0) throw failure("unsupported", "Unknown image task");
  const mod = await create();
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
    put(
      0,
      input instanceof Uint8Array
        ? input
        : new Uint8Array(await input.arrayBuffer()),
    );
    const prepared = read(mod._prepare(kind));
    const { address, size, shape } = prepared;
    const { ort, models } = await runtime(true);
    const report = (progress) => postMessage({ progress });
    if (cached && (cached.task !== task || cached.base !== base)) {
      await cached.session?.release();
      await cached.head?.release();
      cached = undefined;
    }
    if (task === "table") {
      if (tableTokens) put(1, new TextEncoder().encode(JSON.stringify(tableTokens)));
      return await tableStructure(ort, mod, prepared, models, base, report, put, read);
    }
    if (!cached) {
      const bytes = await loadModel(models[task], task, base, report);
      const keys =
        task === "seal" ? null : dictionary(bytes, task === "formula").slice();
      report({ role: task, stage: "initialize", completed: 0, total: 1 });
      const session = await ort.InferenceSession.create(bytes, {
        executionProviders: ["wasm"],
      });
      cached = { task, base, session, keys };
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
onmessage = ({ data }) =>
  analyze(data).then(
    (result) => postMessage({ result }),
    (e) =>
      postMessage({
        error: { code: e.code ?? "runtime_error", message: String(e) },
      }),
  );
