import { withSite } from "./site.mjs";
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
await withSite(async (page, origin) => {
  let opened = 0,
    closed = 0;
  page.on("worker", (w) => {
    opened++;
    w.on("close", () => closed++);
  });
  const r = await page.evaluate(async () => {
    const { inspectPages } = await import("/pdf/inspect.mjs");
    async function run(name, options = {}, abort) {
      const bytes =
        name === "bad"
          ? new TextEncoder().encode("%PDF-broken")
          : new Uint8Array(
              await (await fetch("/" + name + ".pdf")).arrayBuffer(),
            );
      const ctrl = new AbortController();
      const pages = [];
      try {
        const stream = inspectPages(bytes, {
          ...options,
          signal: ctrl.signal,
          onProgress() {
            if (abort) ctrl.abort();
          },
        });
        for (;;) {
          const { done, value } = await stream.next();
          if (done) return { pages, count: value.count, memory: value.memory };
          pages.push([
            value.index,
            value.method,
            value.ocr?.markdown ??
              value.evidence.chars.chars.map((c) => c.char).join(""),
          ]);
        }
      } catch (e) {
        return e.name === "AbortError" ? e.name : e.message;
      }
    }
    return [
      await run("text"),
      await run("scan", {}, true),
      await run("mixed", { first: 1, last: 2 }),
      await run("mixed"),
      await run("encrypted"),
      await run("bad"),
      await run("text", { first: 1 }),
      await run("mixed", { first: 0, last: 1 }),
    ];
  });
  console.log(r.map((v) => v.pages ?? v));
  assert.equal(r[0].pages[0][1], "txt");
  assert.equal(r[1], "AbortError");
  assert.equal(r[2].pages[0][0], 1);
  assert.match(r[2].pages[0][2], /文档识别/);
  assert.equal(r[3].pages.length, 2);
  assert.deepEqual(r[3].pages[1], r[2].pages[0]);
  for (const i of [4, 5]) assert.match(r[i], /Cannot open PDF/);
  assert.match(r[6], /Invalid page range/);
  assert.equal(r[7].pages[0][1], "txt");
  await new Promise((resolve) => setTimeout(resolve, 200));
  assert.equal(opened, 8);
  assert.equal(closed, opened);
  console.log({ opened, closed });
});
