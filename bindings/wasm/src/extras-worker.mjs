import create from "./extras.js";
import { runtime, dictionary } from "./sessions.js";
import { loadModel, failure } from "./cache.js";

// After SHA verification, relax four incorrect scalar annotations in the
// If branches and Loop outputs. Retag TensorType.shape as an unknown field
// of identical wire type. No tensor, operator or cached byte is changed.
function adaptTable(bytes, sha) {
  if (
    sha !== "d57a942af6a2f57d6a4a0372573c696a2379bf5857c45e2ac69993f3b334514b"
  )
    throw failure("unsupported", "Unverified SLANet export");
  for (const [i, name] of [
    [7747913, "_generated_var_1"],
    [7748085, "fill_constant_37.tmp_0"],
    [7754363, "logical_and_0.tmp_0.0"],
    [7754468, "fill_constant_27.tmp_0.0"],
  ]) {
    if (
      bytes[i] !== 18 ||
      bytes[i + 1] !== 0 ||
      new TextDecoder().decode(bytes.subarray(i - 6 - name.length, i - 6)) !==
        name
    )
      throw failure("unsupported", "Unexpected SLANet annotation");
    bytes[i] = 114;
  }
}
// One worker serves serial crops of the same task and model source.
let cached;
async function analyze({ input, task, base }) {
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
    const { address, size, shape } = read(mod._prepare(kind));
    const { ort, models } = await runtime(true);
    const report = (progress) => postMessage({ progress });
    if (cached && (cached.task !== task || cached.base !== base)) {
      await cached.session.release();
      cached = undefined;
    }
    if (!cached) {
      const bytes = await loadModel(models[task], task, base, report);
      const keys =
        task === "seal" ? null : dictionary(bytes, task === "formula").slice();
      report({ role: task, stage: "initialize", completed: 0, total: 1 });
      if (task === "table") adaptTable(bytes, models.table.sha256);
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
    if (task === "table") {
      const boxes = outputs["save_infer_model/scale_0.tmp_0"],
        probs = outputs["save_infer_model/scale_1.tmp_0"];
      put(2, boxes.data);
      put(3, probs.data);
      return read(mod._decode(kind, probs.dims[1], probs.dims[2]));
    }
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
