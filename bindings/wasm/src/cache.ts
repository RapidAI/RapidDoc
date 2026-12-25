export type ImageTask = "orientation" | "table" | "seal" | "formula" | "formula_pdf";
export type Role = "det" | "rec";
export type Progress = {
  provider?: "wasm" | "webgpu" | "webgpu+wasm";
  role: Role | "layout" | ImageTask;
  stage: "download" | "cache" | "initialize" | "inference";
  completed: number;
  total?: number;
};
export type Report = (progress: Progress) => void;
export type Spec = { filename: string; sha256: string };
const name = "rapiddoc-ocr-v1";
export async function clearModelCache() {
  if (typeof caches !== "undefined") await caches.delete(name);
}
export function failure(code: string, message: string) {
  return Object.assign(new Error(message), { code });
}
async function valid(data: Uint8Array, expected: string) {
  const hash = await crypto.subtle.digest(
    "SHA-256",
    data as Uint8Array<ArrayBuffer>,
  );
  return (
    [...new Uint8Array(hash)]
      .map((v) => v.toString(16).padStart(2, "0"))
      .join("") === expected
  );
}
async function download(
  url: URL,
  role: Role | "layout" | ImageTask,
  report: Report,
) {
  const res = await fetch(url, {
    credentials: "omit",
    cache: "no-store",
    referrerPolicy: "no-referrer",
  });
  if (!res.ok || !res.body) throw Error("HTTP " + res.status);
  const total = Number(res.headers.get("Content-Length")) || undefined;
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let completed = 0;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    completed += value.length;
    if (
      completed >
      (role === "formula"
        ? 143920097
        : role === "layout"
          ? 134076426
          : 64 * 1024 * 1024)
    ) {
      await reader.cancel();
      throw Error("Model exceeds download budget");
    }
    chunks.push(value);
    report({ role, stage: "download", completed, total });
  }
  const data = new Uint8Array(completed);
  let offset = 0;
  for (const part of chunks) {
    data.set(part, offset);
    offset += part.length;
  }
  return data;
}
export async function loadModel(
  spec: Spec,
  role: Role | "layout" | ImageTask,
  base: string,
  report: Report,
) {
  const url = new URL(spec.filename, base);
  const key = new URL("/.rapiddoc/" + spec.sha256, location.origin).href;
  let cache: Cache | undefined;
  try {
    cache = await caches.open(name);
    const hit = await cache.match(key);
    if (hit) {
      const bytes = new Uint8Array(await hit.arrayBuffer());
      if (await valid(bytes, spec.sha256)) {
        report({
          role,
          stage: "cache",
          completed: bytes.length,
          total: bytes.length,
        });
        return bytes;
      }
      await cache.delete(key);
    }
  } catch {
    cache = undefined;
  }
  let bytes;
  try {
    bytes = await download(url, role, report);
  } catch (e) {
    throw failure("download_failed", role + ": " + String(e));
  }
  if (!(await valid(bytes, spec.sha256)))
    throw failure("integrity_failed", role + " SHA-256 mismatch");
  try {
    await cache?.put(key, new Response(bytes));
  } catch {
    /* quota and private browsing: keep verified bytes in memory */
  }
  return bytes;
}

export interface Timing {
  providers?: Partial<Record<Role, "wasm" | "webgpu">>;
  download: number;
  initialize: number;
  preprocess: number;
  inference: number;
  postprocess: number;
}
