import { chromium } from "playwright-core";
import { readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import assert from "node:assert/strict";
const dist = process.env.TEST_RELEASE ? "target/release-site/dist/pdf/" : "dist/pdf/";
const server = createServer((req, res) => {
  const path = req.url.slice(1);
  if (path === "favicon.ico") return res.writeHead(204).end();
  if (!path)
    return res
      .writeHead(200, { "Content-Type": "text/html" })
      .end("<!doctype html>");
  if (path === "pdf.mjs") {
    const module = readFileSync(dist + "pdf.mjs","utf8").replace(
      "lib.ccall = (name, type, types, args) => {",
      "$& if (self.counts && name in self.counts) self.counts[name]++;",
    );
    return res.writeHead(200, { "Content-Type": "text/javascript" }).end(module);
  }
  if (path === "worker.js")
    return res.writeHead(200, { "Content-Type": "text/javascript" }).end(`
 import {evidence} from "./rapiddoc_web_pdf.js";
 import {openPdf} from "./pdf.mjs";
 try{
 Error.stackTraceLimit=40;const {open,finish}=await openPdf()
 const run=async data=>{
   const doc=open(data,0,1)
   try{
     const image=await createImageBitmap(new Blob([doc.render(0).png]))
     const ctx=new OffscreenCanvas(320,416).getContext("2d")
     ctx.drawImage(image,0,0,320,416)
     image.close()
     const pixels=ctx.getImageData(0,0,320,416).data
     return {count:doc.count,bytes:pixels.length,ink:pixels.filter(v=>v<245).length}
   }finally{doc.close()}
 }
 const data=new Uint8Array(await (await fetch('/demo.pdf')).arrayBuffer())
 const pair=[await run(data),await run(data),{}]
 for(const name of ["text","rotate","scan","mixed","system","clip"]){
 const bytes=new Uint8Array(await (await fetch("/"+name+".pdf")).arrayBuffer())
 console.log(name)
 const value=JSON.parse(evidence(bytes,0))
 console.log("characters",value.chars.chars.length, value.images.image_infos.length)
 const route=open(bytes)
 pair[2][name]={...value,method:route.method(0)};if(!route.render(0).png.length)throw Error("No pixels")
 route.close()
 }
 const thesis=new Uint8Array(await (await fetch("/thesis.pdf")).arrayBuffer())
 self.counts={FPDF_LoadMemDocument64:0,FPDF_CloseDocument:0}
 const doc=open(thesis,7,8)
 if(doc.indices().join()!=="7")throw Error("Incorrect PDF range")
 const region={label:"table",order:3,score:0.99,coordinate:[84,618,511,680]}
 const plan=async(regions,scale=1,table=true)=>{
   const result=await doc.parsePage({index:7,scale,regions},{table},
     ()=>{throw Error("Unexpected table OCR")},(_,plan)=>plan)
   return result.document
 }
 pair.push((await plan([region])).tables)
 const formula={label:"inline_formula",order:4,score:0.99,coordinate:[100,643,120,654]}
 pair.push((await plan([region,formula])).tables)
 pair.push((await plan([region],1,false)).tables)
 const {scale}=doc.render(7)
 const scaled=[region,formula].map(r=>({...r,coordinate:r.coordinate.map(n=>n*scale)}))
 const fallback=await plan(scaled,scale)
 const tokens=fallback.table_tokens[3] ?? []
 console.log("Native table tokens",tokens.length)
 if(tokens.filter(t=>/^[0-9]+$/.test(t.text)).map(t=>t.text).join(",")!=="10,200,40,233,40,80")throw Error("Native column mismatch")
 if(tokens.find(t=>t.text==="233").bbox[0]>=tokens.find(t=>t.text==="80").bbox[0])throw Error("Native box order")
 const request={index:7,scale,regions:[]}
 let reads=0
 const read=async()=>{reads++;return []}
 const native=await doc.parsePage(request,{},read,input=>!!input.native)
 if(!native.document||native.method!=="txt"||reads)throw Error("Unnecessary OCR")
 const retry=await doc.parsePage(request,{},read,input=>{
   if(input.native)throw Object.assign(Error("Native crops"),{code:"native_ocr_required"})
   return !!input.lines && !!input.supplement?.blocks
 })
 if(!retry.document||retry.method!=="ocr"||reads!==1)throw Error("OCR retry mismatch")
 let attempts=0
 try{
   await doc.parsePage(request,{},read,async()=>{attempts++;throw Object.assign(Error("retry limit"),{code:"native_ocr_required"})})
   throw Error("Expected rejection")
 }catch(e){if(e.message!=="retry limit"||attempts!==2||reads!==2)throw e}
 doc.close()
 console.log("PDFium",JSON.stringify(self.counts))
 if(self.counts.FPDF_LoadMemDocument64!==1||self.counts.FPDF_CloseDocument!==1)throw Error("PDFium handle lifetime")
 self.counts=null
 const bbox=[0,0,100,80]
 const continuation=[1,2].map(id=>{
   const html='<table><tr><th>ID</th><th>Name</th></tr><tr><td>'+id+'</td><td>'+('AB'[id-1])+'</td></tr></table>'
   const lines=[{bbox,spans:[{bbox,html,type:"table"}]}]
   const table={type:"table",bbox,blocks:[{bbox,lines,type:"table_body"}]}
   return {page_idx:id+3,page_size:[200,200],discarded_blocks:[],preproc_blocks:[table],para_blocks:[table]}
 })
 pair.push(finish(continuation,4,6).markdown)
 const [a,b]=continuation
 for(const pages of [[a],[b,a],[a,a],[a,{...b,page_idx:6}],[a,b,b]]){
   let rejected=false
   try{finish(pages,4,6)}catch{rejected=true}
   if(!rejected)throw Error("Accepted incomplete or unordered source pages")
 }
 const block=(text,top,widths,indent=0)=>({
   type:"text",bbox:[0,top,400,top+12*widths.length-2],
   lines:widths.map((right,i)=>({bbox:[i?0:indent,top+i*12,right,top+i*12+10],
     spans:[{type:"text",content:i?"continued body text":text}]}))
 })
 const blank={page_idx:6,page_size:[600,600],discarded_blocks:[],preproc_blocks:[],para_blocks:[]}
 const paragraph=finish([
   {...blank,page_idx:4,preproc_blocks:[block("Previous",100,[400,400,400,400])]},
   {...blank,page_idx:5,preproc_blocks:[block("continuation",10,[400,340]),block("Indented",50,[400,400,400,250],20)]},
   blank
 ],4,7)
 if(paragraph.middle_json.map(p=>p.page_idx).join()!=="0,1,2"||
    !paragraph.middle_json[1].para_blocks[0].lines_deleted||
    paragraph.middle_json[2].para_blocks.length||
    paragraph.markdown.split("continuation").length!==2)
   throw Error("Broken cross-page paragraph or blank tail: "+JSON.stringify(paragraph))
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
          : dist + path,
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
