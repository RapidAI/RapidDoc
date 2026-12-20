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
        for await (const p of parsePdfPages(bytes)) {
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
  await page.goto(origin + "/site");
  await page.locator("input").setInputFiles("tests/pdf/text.pdf");
  await page.getByText("解析完成", { exact: true }).waitFor({ timeout: 60000 });
  assert.equal(await page.locator("pre").textContent(), result[0].text);
});
