import { withSite } from "./site.mjs";
import assert from "node:assert/strict";

await withSite(async (page) => {
  const models = [];
  page.on("request", r => {
    if (r.url().includes("lynxtsr")) models.push(r.url());
  });
  const result = await page.evaluate(async () => {
    const { parsePdfPages } = await import("/index.js");
    const bytes = new Uint8Array(await (await fetch("/thesis.pdf")).arrayBuffer());
    const pages = [];
    let whole;
    for await (const page of parsePdfPages(bytes, { first: 7, last: 8, regions: { table: true }, onDocument: doc => { whole = doc; } })) {
      pages.push({ index: page.index, ...page.document });
    }
    const { openPdf } = await import("/pdf/pdf.mjs");
    const runtime = await openPdf();
    const doc = runtime.finish(pages.flatMap(p => p.middle_json));
    const first = pages[0].middle_json[0];
    const two = runtime.finish([first, { ...first, page_idx: 8 }], 7, 9);
    if (first.page_idx !== 7 || whole.middle_json[0].page_idx !== 0 ||
        JSON.stringify(whole) !== JSON.stringify(doc))
      throw Error("Page iterator and document output disagree");
    return {
      index: pages.map(p => p.index),
      markdown: doc.markdown,
      indices: two.middle_json.map(p => p.page_idx),
      pageTable: pages[0].markdown.match(/<table[\s\S]*?<\/table>/)?.[0],
    };
  });
  assert.deepEqual(models, [], "An accepted PDF table must not load LynxTSR");
  assert.deepEqual(result.index, [7]);
  assert.deepEqual(result.indices, [0, 1]);
  const table = result.markdown.match(/<table[\s\S]*?<\/table>/)?.[0];
  assert.equal(result.pageTable, table);
  assert.ok(table);
  assert.equal(table.match(/<tr>/g).length, 3);
  assert.match(table, /<tr><td>患肺癌<\/td><td>10<\/td><td>200<\/td><td>40<\/td><\/tr>/);
  assert.match(table, /<tr><td>不患肺癌<\/td><td>233<\/td><td>40<\/td><td>80<\/td><\/tr>/);
});
