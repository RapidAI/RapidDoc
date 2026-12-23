import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { loadModel, clearModelCache } from "../dist/cache.js";
globalThis.location = { origin: "https://local.test" };
const data = Uint8Array.of(1, 2, 3, 4);
const spec = {
  filename: "test.onnx",
  sha256: createHash("sha256").update(data).digest("hex"),
};
let offline = false,
  quota = false,
  corrupt = false,
  hits = 0;
const store = new Map(),
  progress = [];
globalThis.caches = {
  open: async () => ({
    match: (key) => store.get(key)?.clone(),
    delete: (key) => store.delete(key),
    put: (key, value) => {
      if (quota) throw Error("quota");
      store.set(key, value);
    },
  }),
  delete: () => store.clear(),
};
globalThis.fetch = async (url, opts) => {
  assert.equal(url.href, "https://local.test/models/test.onnx");
  assert.equal(opts.credentials, "omit");
  hits++;
  if (offline) throw Error("offline");
  return new Response(
    new ReadableStream({
      start(c) {
        c.enqueue(data.slice(0, 2));
        c.enqueue(corrupt ? data.slice(0, 2) : data.slice(2));
        c.close();
      },
    }),
  );
};
const load = (s = spec) =>
  loadModel(s, "det", "https://local.test/models/", (e) => progress.push(e));
assert.deepEqual(await load(), data);
assert.deepEqual(
  progress.map((e) => e.completed),
  [2, 4],
);
offline = true;
assert.deepEqual(await load(), data);
assert.equal(hits, 1);
await assert.rejects(load({ ...spec, sha256: "0".repeat(64) }), {
  code: "download_failed",
});
store.set([...store.keys()][0], new Response("bad"));
await assert.rejects(load(), { code: "download_failed" });
assert.equal(store.size, 0);
offline = false;
corrupt = true;
await assert.rejects(load(), { code: "integrity_failed" });
corrupt = false;
quota = true;
assert.deepEqual(await load(), data);
assert.equal(store.size, 0);
quota = false;
await load();
await clearModelCache();
assert.equal(store.size, 0);
delete globalThis.caches;
assert.deepEqual(await load(), data);
console.log("cache tests passed");
