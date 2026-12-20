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
      readFileSync("tests/layout/columns.md", "utf8"),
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
 const crops=model.exportPage(png,{...req,prepare_regions:{formula:true,table:true,seal:true}})
 result.cropTypes=[...crops.assets.values()].map(png=>png[25])
 const line=(text,l,t,r,b)=>({text,points:[[l,t],[r,t],[r,b],[l,b]],confidence:1})
 result.rich=model.exportPage(png,{...req,formula_results:["x^2","a=b"],
   region_results:{4:"<table><tr><td>cell</td></tr></table>",5:"stamp"},
   lines:[line("left",21,21,86,44),line("right",133,21,229,44),line("(2.1)",191,64,229,85)]
 }).markdown
 await model.release()
 postMessage({...result,...geometry})
 }catch(e){postMessage(String(e)+" "+e.stack)}
 `,
);
