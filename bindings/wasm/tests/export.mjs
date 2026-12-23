import { withSite } from "./site.mjs";
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
await withSite(async (page, origin) => {
  const result = await page.evaluate(async () => {
    const { parsePdfPages } = await import("/index.js");
    const results = [];
    for (const name of ["text", "scan", "mixed"]) {
      const bytes = new Uint8Array(
        await (await fetch("/" + name + ".pdf")).arrayBuffer(),
      );
      try {
        const documents = [];
        for await (const p of parsePdfPages(bytes, {
          onDocument: doc => documents.push(doc),
        })) {
          if (documents.length) throw Error("Finalized before the iterator drained");
          const d = p.document;
          results.push({
            name,
            index: p.index,
            method: p.method,
            text: d.markdown,
            regions: p.layout.regions.map((r) => r.label),
            items: d.content_list_json.length,
            assets: d.assets.size,
          });
        }
        const doc = documents[0];
        if (documents.length !== 1 || doc.middle_json.length !== (name === "mixed" ? 2 : 1) ||
            doc.middle_json.some((p, i) => p.page_idx !== i) ||
            !doc.markdown.includes("RapidDoc") || !doc.content_list_json.length)
          throw Error("Incomplete PDF output");
      } catch (e) {
        results.push({ name, error: e.message });
      }
    }
    return results;
  });
  console.log(JSON.stringify(result));
  writeFileSync("target/export-web.json", JSON.stringify(result, null, 2));
  assert.equal(result.length, 4);
  for (const p of result) {
    assert(!p.error, p.error);
    assert(p.items > 0);
    assert.match(p.text, /RapidDoc/);
  }
  assert.equal(result[0].text, result[2].text);
  assert.equal(result[1].text, result[3].text);
  assert.match(result[1].text, /中英文测试/);
  await page.evaluate(async () => {
    const { parsePdfPages } = await import("/index.js");
    const input = new Uint8Array(await (await fetch("/mixed.pdf")).arrayBuffer());
    let completed = 0;
    const options = { onDocument: () => completed++ };
    const stream = parsePdfPages(input, options);
    const first = await stream.next();
    if (first.value.index !== 0) throw Error("Lost first page");
    await stream.return();
    if (completed) throw Error("Early exit exported a partial document");
    const controller = new AbortController();
    const stopped = parsePdfPages(input, { ...options, signal: controller.signal });
    await stopped.next();
    controller.abort();
    const error = await stopped.next().then(() => null, e => e.name);
    if (error !== "AbortError" || completed) throw Error("Cancelled PDF was finalized");
    for await (const page of parsePdfPages(input, { ...options, first: 1 })) {
      if (page.index !== 1) throw Error("Partial range returned the wrong page");
    }
    if (completed !== 1) throw Error("Fresh iteration failed after cancellation");
  });
  const partial = await page.evaluate(async (input) => {
    const { parsePdfPages } = await import("/index.js");
    const { openPdf } = await import("/pdf/pdf.mjs");
    const bytes = Uint8Array.from(atob(input), c => c.charCodeAt(0));
    const pdf = (await openPdf()).open(bytes);
    const initial = pdf.method(0);
    pdf.close();
    const pages = [];
    for await (const page of parsePdfPages(bytes)) {
      pages.push([page.method, page.document.markdown.trim().split(/\s*\n\s*/)]);
    }
    return { initial, pages };
  }, readFileSync("tests/pdf/partial.pdf").toString("base64"));
  assert.equal(partial.initial, "txt");
  assert.deepEqual(partial.pages, [["ocr", [
    "First native line in the document.",
    "Missing line from the image.",
    "Last native line in the document.",
  ]]]);
  await page.goto(origin + "/site");
  await page.locator("input").setInputFiles("tests/pdf/text.pdf");
  await page.getByText("解析完成", { exact: true }).waitFor({ timeout: 60000 });
  assert.equal(await page.locator("pre").textContent(), result[0].text);
});
