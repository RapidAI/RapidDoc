import { withSite } from "./site.mjs";
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
await withSite(
  async (page, origin) => {
    const actual = await page.evaluate(
      () =>
        new Promise((resolve, reject) => {
          const worker = new Worker("/run.js", { type: "module" });
          worker.onmessage = (e) => resolve(e.data);
          worker.onerror = (e) => reject(Error(e.message));
          setTimeout(() => reject(Error("Layout timeout")), 120000);
        }),
    );
    if (typeof actual === "string") throw Error(actual);
    assert.deepEqual(actual.cropTypes, [2, 2, 2, 2]); // PNG truecolor RGB
    assert.match(actual.rich, /\\tag\{2\.1\}/);
    assert.match(actual.rich, /left\s*\$x\^2\$\s*right/);
    assert.match(actual.rich, /<td>cell<\/td>/);
    assert.match(actual.rich, /stamp/);
    assert.deepEqual(actual.rounds, [["formula", "formula", "table", "seal"], ["ocr", "ocr"]]);
    assert.deepEqual(actual.managed.formula_results, ["x^2", null]);
    assert.equal(actual.managed.region_results[5], "stamp");
    assert.match(actual.managed.region_results[4], /<p>A&amp;B<\/p>/);
    assert.equal(actual.nativeTable.region_results[4], "accepted");
    assert.equal(actual.modelTable.region_results[4], "<table><tr><td>cell</td></tr></table>");
    writeFileSync("target/layout-web.json", JSON.stringify(actual));
    const expected = JSON.parse(readFileSync("tests/layout/columns.png.json"));
    console.log(
      actual.shapes,
      actual.regions.length,
      actual.invalid,
      actual.overlap,
    );
    for (const k of ["turns", "overlap", "invalid"])
      assert.equal(actual[k], expected[k]);
    assert.equal(actual.regions.length, expected.regions.length);
    let score = 0,
      polygon = 0;
    for (const [i, r] of actual.regions.entries()) {
      const b = expected.regions[i];
      for (const key of ["cls_id", "label", "order", "coordinate"])
        assert.deepEqual(r[key], b[key]);
      score = Math.max(score, Math.abs(b.score - r.score));
      polygon = Math.max(
        polygon,
        ...r.polygon_points
          .flat()
          .map((v, j) => Math.abs(v - b.polygon_points.flat()[j])),
      );
    }
    console.log({ score, polygon });
    assert.equal(
      actual.markdown,
      readFileSync("tests/layout/columns.md", "utf8").replaceAll("\r\n", "\n"),
    );
    assert(score <= 1e-3 && polygon <= 0.1);
  },
  `
 import {openOcr} from "./ocr-engine.js";
 import {openLayout} from "./layout-engine.mjs"
 try{
 const model=await openLayout(new URL("./models/",self.location))
 const png=new Uint8Array(await(await fetch("/columns.png")).arrayBuffer())
 const result=await model.analyze(png)
 const geometry=model.geometry()
 const lines=(await(await openOcr())(png,new URL("./models/",self.location).href,()=>{})).content_list_json
 const doc=model.exportPage(png,{...result,index:0,scale:1,lines})
 result.markdown=doc.markdown
 // Fixed detections isolate Rust assembly from changes to model weights.
 const regions=[
   ["text",[20,20,230,45]],["inline_formula",[90,20,130,45]],
   ["display_formula",[65,60,145,90]],["formula_number",[190,63,230,86]],
   ["table",[20,120,180,190]],["seal",[210,220,290,290]]
 ].map(([label,coordinate],order)=>({label,coordinate,order,score:0.99}))
 const req={...result,index:0,scale:1,regions}
 // The same RGB8 pixels with and without a PNG transparent-colour key.
 for(const [encoded,expected] of [
   ["iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAKklEQVR4nGN45qZBU8QwasGoBaMWjFowasGoBaMWjFowasGoBaMWDBULAOd3UEwqGzZ+AAAAAElFTkSuQmCC","230,70,40,255"],
   ["iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAABnRSTlMA5gBGACiIkGxmAAAAKklEQVR4nGN45qZBU8QwasGoBaMWjFowasGoBaMWjFowasGoBaMWDBULAOd3UEwqGzZ+AAAAAElFTkSuQmCC","255,255,255,255"],
 ]){
   const crop={width:32,height:32,index:0,scale:1,regions:[
     {label:"seal",order:0,score:1,coordinate:[1,1,31,31]}
   ]}
   await model.recognizeRegions(Uint8Array.from(atob(encoded),c=>c.charCodeAt(0)),
     crop,{}, {prepare:{seal:true}},async ([job],assets)=>{
       const image=await createImageBitmap(new Blob([assets.get(job.id)]))
       const ctx=new OffscreenCanvas(1,1).getContext("2d")
       ctx.drawImage(image,0,0)
       image.close()
       if(ctx.getImageData(0,0,1,1).data.join()!==expected)throw Error("Incorrect RGB or alpha")
       return [[]]
     })
 }
 const line=(text,l,t,r,b)=>({text,points:[[l,t],[r,t],[r,b],[l,b]],confidence:1})
 result.rounds=[]
 const projected={4:[{text:"cell",bbox:[1,1,10,10]}]}
 const prepare={table:true,seal:true,formula:true}
 result.managed=await model.recognizeRegions(png,req,{}, {prepare,table_tokens:projected},async(jobs,assets)=>{
   result.cropTypes ??= [...assets.values()].map(png=>png[25])
   result.rounds.push(jobs.map(j=>j.kind))
   return jobs.map(j=>{
     if (!assets.get(j.id)?.length) throw Error("missing crop")
     if(j.kind==="formula")return j.slot===0?["x^2"]:null
     if(j.kind==="seal")return [{score:1}]
     if(j.kind==="ocr")return [line(j.region==="seal"?"stamp":"A&B",1,1,11,11),{...line("noise",1,1,2,2),confidence:0.1}]
     return {complete:false,html:""}
   })
 })
 const fail=()=>{throw Error("unexpected inference")}
 result.nativeTable=await model.recognizeRegions(png,req,{}, {prepare:{table:true,skip:{4:true}},html:{4:"accepted"}},fail)
 await model.recognizeRegions(png,req,{}, {prepare:{}},fail)
 result.modelTable=await model.recognizeRegions(png,req,{}, {prepare:{table:true},table_tokens:projected},async jobs=>{
   if(jobs.length!==1||jobs[0].kind!=="table")fail()
   return [{complete:true,html:"<table><tr><td>cell</td></tr></table>"}]
 })
 let calls=0
 const rebound=await model.recognizeRegions(png,req,{}, {prepare:{table:true},table_tokens:projected},async ([job])=>{
   calls++
   if(job.kind==="ocr")return [[line("new",1,1,11,11)]]
   return [{complete:false,html:"<table><tr><td>cell</td></tr></table>",cell_bboxes:[[0,0,160,70]],logic_points:[[0,0,0,0]]}]
 })
 if(calls!==2||!rebound.region_results[4]?.includes("<td>new</td>"))throw Error("Grid reuse failed")
 const partialDoc=model.exportPage(png,{...req,...result.managed,lines:[line("left",21,21,86,44),line("right",133,21,229,44)]})
 if(partialDoc.markdown.includes("images//")||!partialDoc.assets.size)throw Error("Invalid asset prefix")
 // Text recovery can retain a crop in middle_json without a Markdown image.
 const links=[...partialDoc.markdown.matchAll(/images\\/([a-f0-9]+\\.png)/g)]
 if(!links.length||links.some(([,name])=>!partialDoc.assets.get(name)?.length))
   throw Error("Unresolved page attachment: "+partialDoc.markdown)
 for(const name of partialDoc.assets.keys()){
   if(!JSON.stringify(partialDoc.middle_json).includes(name))throw Error("Orphan asset: "+name)
 }
 if(!partialDoc.markdown.includes("x^2")||!partialDoc.markdown.includes("stamp"))throw Error(partialDoc.markdown)
 // A title stroke crosses the left edge at x=57. Repeated decoder output
 // may expand this inline crop once, without re-running its neighbor.
 const clipped={...req,regions:[{label:"inline_formula",coordinate:[59,52,798,88],order:0,score:1}]}
 const bounds=[]
 const retried=await model.recognizeRegions(png,clipped,{}, {prepare:{formula:true}},async ([job],assets)=>{
   if(!assets.get(job.id)?.length)fail()
   bounds.push(job.bbox[0])
   return [[bounds.length===1?"x ".repeat(128):"x+1"]]
 })
 if(bounds.length!==2||bounds[1]>=bounds[0]||retried.formula_results[0]!=="x+1")
   throw Error("Missing inline formula retry "+JSON.stringify(bounds))
 const local=await model.recognizeRegions(png,req,{}, {prepare:{table:true}},async ([job])=>{
   if(job.kind==="ocr")return [[line("local",1,1,11,11)]]
   if(job.tokens[0].text!=="local")fail()
   return [{html:"<table><tr><td>local</td></tr></table>",complete:true}]
 })
 if(!local.region_results[4]?.includes("<td>local</td>"))fail()
 const empty=await model.recognizeRegions(png,req,{}, {prepare:{seal:true}},async ([job])=>{
   if(job.kind!=="seal")fail()
   return [[]]
 })
 if(5 in empty.region_results)fail()
 result.rich=model.exportPage(png,{...req,formula_results:["x^2","a=b"],
   region_results:{4:"<table><tr><td>cell</td></tr></table>",5:"stamp"},
   lines:[line("left",21,21,86,44),line("right",133,21,229,44),line("(2.1)",191,64,229,85)]
 }).markdown
 // The top margin is blank. The title below it contains real pixels.
 const bbox=[50,10,110,30]
 const text="Native"
 const chars=[...text].map((char,i)=>({char,char_idx:i,bbox:[50+10*i,10,60+10*i,30]}))
 const native={blocks:[{lines:[{rotation:0,bbox,spans:[{text,bbox,chars}]}]}]}
 const region=bottom=>[{label:"text",order:0,score:0.99,coordinate:[40,2,780,bottom]}]
 const clean=model.exportPage(png,{...req,regions:region(49),native})
 if(!clean.markdown.includes(text))throw Error("Lost native row: "+clean.markdown)
 try{
   model.exportPage(png,{...req,regions:region(99),native})
   throw Error("Missing OCR request for visible gap")
 }catch(e){if(e.code!=="native_ocr_required")throw e}
 const mixed=model.exportPage(png,{...req,regions:region(99),supplement:native,lines:[
   line("duplicate",50,10,110,30),line("Missing",50,51,750,90)
 ]}).markdown
 if(mixed.includes("duplicate")||mixed.split(text).length!==2||mixed.split("Missing").length!==2)
   throw Error("Incorrect mixed text: "+mixed)
 const lost=model.exportPage(png,{...req,regions:[],lines:[
   line("First",50,50,200,80),line("Second",50,85,200,115)
 ]}).markdown
 if(!lost.includes("First")||!lost.includes("Second"))throw Error("Lost body: "+lost)
 await model.release()
 postMessage({...result,...geometry})
 }catch(e){postMessage(String(e)+" "+e.stack)}
 `,
);
