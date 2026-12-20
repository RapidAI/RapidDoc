import { chromium } from "playwright-core";
import { readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import assert from "node:assert/strict";
const server = createServer((req, res) => {
  const path = req.url.slice(1);
  if (path === "favicon.ico") return res.writeHead(204).end();
  if (!path)
    return res
      .writeHead(200, { "Content-Type": "text/html" })
      .end("<!doctype html>");
  if (path === "worker.js")
    return res.writeHead(200, { "Content-Type": "text/javascript" }).end(`
 import {classify,evidence,raster} from "./rapiddoc_web_pdf.js";
 import {openPdf} from "./pdf.mjs";
 try{
 Error.stackTraceLimit=40;const {preview:run,analyzePage,finish}=await openPdf()
 const data=new Uint8Array(await (await fetch('/demo.pdf')).arrayBuffer())
 const pair=[run(data),run(data),{}]
 for(const name of ["text","rotate","scan","mixed","system","clip"]){
 const bytes=new Uint8Array(await (await fetch("/"+name+".pdf")).arrayBuffer())
 console.log(name)
 const value=JSON.parse(evidence(bytes,0))
 console.log("characters",value.chars.chars.length, value.images.image_infos.length)
 const route=JSON.parse(classify(bytes,0))
 pair[2][name]={...value,method:route.classification.method};if(!raster(bytes,0).length)throw Error("No pixels")
 }
 const thesis=new Uint8Array(await (await fetch("/thesis.pdf")).arrayBuffer())
 const region={label:"table",order:3,score:0.99,coordinate:[84,618,511,680]}
 pair.push(analyzePage(thesis,7,1,[region]).tables)
 const formula={label:"inline_formula",order:4,score:0.99,coordinate:[100,643,120,654]}
 pair.push(analyzePage(thesis,7,1,[region,formula]).tables)
 pair.push(analyzePage(thesis,7,1,[region],false).tables)
 const bbox=[0,0,100,80]
 const continuation=[1,2].map(id=>{
   const html='<table><tr><th>ID</th><th>Name</th></tr><tr><td>'+id+'</td><td>'+('AB'[id-1])+'</td></tr></table>'
   const lines=[{bbox,spans:[{bbox,html,type:"table"}]}]
   const table={type:"table",bbox,blocks:[{bbox,lines,type:"table_body"}]}
   return {page_size:[200,200],discarded_blocks:[],preproc_blocks:[table],para_blocks:[table]}
 })
 pair.push(finish(continuation).markdown)
 postMessage(pair)
 }catch(e){postMessage(String(e)+' '+e.stack)}
 `);
  if (!/^[\w.-]+$/.test(path)) return res.writeHead(404).end();
  try {
    const data = readFileSync(
      path === "thesis.pdf" ? "../../demo/pdfs/示例1-论文模板.pdf" : path === "demo.pdf"
        ? "../../demo/pdfs/demo1.pdf"
        : path.endsWith(".pdf")
          ? "tests/pdf/" + path
          : "dist/pdf/" + path,
    );
    res
      .writeHead(200, {
        "Content-Type": path.endsWith(".wasm")
          ? "application/wasm"
          : "text/javascript",
      })
      .end(data);
  } catch {
    res.writeHead(404).end();
  }
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
let browser, result;
try {
  browser = await chromium.launch({ channel: "chrome" });
  const page = await browser.newPage();
  page.on("console", (m) => console.log(m.text().slice(0, 180)));
  await page.goto("http://127.0.0.1:" + server.address().port);
  result = await page.evaluate(
    () =>
      new Promise((resolve, reject) => {
        const w = new Worker("/worker.js", { type: "module" });
        w.onmessage = (e) => resolve(e.data);
        w.onerror = (e) => reject(Error(e.message));
        setTimeout(() => reject(Error("worker timeout")), 20000);
      }),
  );
  if (Array.isArray(result))
    writeFileSync("target/web-pdf.json", JSON.stringify(result[2]));
  else console.log(result);
  assert(Array.isArray(result));
  assert.deepEqual(result[0], result[1]);
  assert.equal(result[3][3].table_parse_method, "docvortex_native");
  assert.equal(result[3][3].html.match(/<tr>/g).length, 3);
  assert.deepEqual(result[4], {}, "formula overlap must leave the table for model inference");
  assert.deepEqual(result[5], {}, "disabled table recognition must skip DocVortex");
  assert.equal(result[6].match(/<table>/g)?.length, 1, result[6]);
  assert.match(result[6], /<td>1<\/td><td>A<\/td><\/tr><tr><td>2<\/td><td>B<\/td>/);
  assert.equal(result[0].count, 13);
  assert.equal(result[0].bytes, 320 * 416 * 4);
  assert(result[0].ink > 0 && result[0].ink < 320 * 416 * 3);
} finally {
  await browser?.close();
  server.close();
}
for (const name of ["text", "rotate", "scan", "mixed", "system", "clip"]) {
  const native = JSON.parse(readFileSync("tests/pdf/" + name + ".pdf.json"));
  const actual = result[2][name];
  if (name === "system" || name === "clip") {
    // Unembedded Helvetica uses platform font substitution. Compare all
    // non-metric fields and report the actual difference without tolerance.
    let delta = 0;
    for (const [i, c] of actual.chars.chars.entries()) {
      for (const key of ["bbox", "tight_bbox", "loose_bbox"]) {
        const ref = native.chars.chars[i][key];
        if (ref)
          delta = Math.max(
            delta,
            ...ref.map((v, j) => Math.abs(v - c[key][j])),
          );
        delete c[key];
        delete native.chars.chars[i][key];
      }
    }
    console.log(name, "substituted font maximum deviation (pt)", delta);
    for (const key of ["tight_bboxes", "loose_bboxes"]) {
      delete actual.chars[key];
      delete native.chars[key];
    }
  }
  assert.deepEqual(actual, native, name);
}
