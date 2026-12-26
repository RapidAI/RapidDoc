import { withSite } from "./site.mjs";
import assert from "node:assert/strict";

await withSite(async (page) => {
  const requests = [];
  page.on("request", (r) => {
    if (r.url().endsWith(".onnx")) requests.push(new URL(r.url()).pathname);
  });

  const results = await page.evaluate(async () => {
    const { openPdf } = await import("/pdf/pdf.mjs");
    const { createImageAnalyzer } = await import("/index.js");

    const pdf = await openPdf();
    const analyzer = createImageAnalyzer();
    try {
      const fetchBytes = async (u) => new Uint8Array(await (await fetch(u)).arrayBuffer());

      // 1. Scan / dual-layer OCR gate on demo/pdfs/05.pdf
      const scanDoc = pdf.open(await fetchBytes("/scan05.pdf"), 0, 1);
      let scanGate;
      try {
        scanGate = scanDoc.formulaRegions(0, [[0, 0, 400, 400]], 0, 0, true).meta;
      } finally {
        scanDoc.close();
      }

      // 2. Real formula regions in Chrome (PDFium WASM -> extras.wasm -> ORT Web WASM)
      const cases = [
        {
          name: "thesis_p5_eq1_eq2",
          url: "/thesis.pdf",
          pageIndex: 5,
          // PDF points at scale 1.0 (passing width=0, height=0 falls back to scale=1.0 -> exact pt coords)
          bboxes: [
            [255.0, 392.0, 345.0, 445.0],
            [245.0, 470.0, 360.0, 525.0],
          ],
        },
        {
          name: "demo1_p2_eq2",
          url: "/demo1.pdf",
          pageIndex: 2,
          bboxes: [[270.0, 405.0, 460.0, 455.0]],
        },
        {
          name: "demo2_p1_eq1",
          url: "/demo2.pdf",
          pageIndex: 1,
          bboxes: [[360.0, 385.0, 560.0, 420.0]],
        },
        {
          name: "legacy_operator",
          url: "/demo1.pdf",
          pageIndex: 3,
          bboxes: [[282.96, 279.36, 398.88, 310.32]],
        },
        {
          name: "glyph_conflict",
          url: "/demo1.pdf",
          pageIndex: 2,
          bboxes: [[434.16, 497.52, 453.24, 510.12]],
        },
        {
          name: "split_superscript",
          url: "/demo2.pdf",
          pageIndex: 2,
          bboxes: [[340.2, 134.28, 533.52, 162.36]],
        },
      ];

      const preds = [];
      for (const c of cases) {
        const doc = pdf.open(await fetchBytes(c.url), c.pageIndex, c.pageIndex + 1);
        try {
          const extracted = doc.formulaRegions(c.pageIndex, c.bboxes, 0, 0, false);
          for (let i = 0; i < extracted.meta.regions.length; i++) {
            const region = extracted.meta.regions[i];
            const bmps = extracted.bmps.subarray(
              region.bmp_offset,
              region.bmp_offset + region.bmp_len,
            );
            const t0 = performance.now();
            const pred = await analyzer.analyzeImage(bmps, "formula_pdf", {
              pdfFormula: { nodes: region.nodes, bmps },
            });
            preds.push({
              name: `${c.name}#${i}`,
              born_digital: extracted.meta.born_digital,
              nodes: region.nodes.length,
              ms: Math.round(performance.now() - t0),
              ...pred,
            });
          }
        } finally {
          doc.close();
        }
      }
      return { scanGate, preds };
    } finally {
      analyzer.dispose();
    }
  });

  console.log("WASM scan gate:", results.scanGate.born_digital, results.scanGate.gate_reason);
  assert.equal(results.scanGate.born_digital, false);

  for (const p of results.preds) {
    console.log(
      `WASM_PARITY|${p.name}|nodes=${p.nodes}|ok=${p.ok}|min=${p.min_conf.toFixed(4)}|ms=${p.ms}|latex=${p.latex}`,
    );
    assert.equal(p.born_digital, true, p.name);
    if (p.name === "legacy_operator#0") assert.match(p.latex, /i - 1/);
    if (p.name === "glyph_conflict#0" || p.name === "split_superscript#0") {
      assert.equal(p.ok, false);
      assert.equal(p.latex, "");
      assert.equal(p.reason, p.name === "glyph_conflict#0" ? "glyph_conflict" : "operator_script");
      continue;
    }
    assert.equal(p.ok, true, `${p.name} failed: ${JSON.stringify(p)}`);
  }

  // Exact LaTeX assertions matching Desktop Rust & Python
  assert.equal(
    results.preds[0].latex,
    String.raw`\sum\limits_{\mathrm{i} = 1}^{+ \infty} \frac{1}{n^{2}} = \frac{\pi^{2}}{6} \text{。}`,
  );
  assert.equal(
    results.preds[1].latex,
    String.raw`\frac{1}{\sqrt{2 \pi}} \int\limits_{\mathbf{R}} e^{- \frac{x^{2}}{2}} = 1 \text{。}`,
  );
  assert.equal(
    results.preds[2].latex,
    String.raw`Q_{\%} = a + b ( \Delta P ) + \frac{Y}{1 + \exp \left( \frac{T - T_{\mathrm{half}}}{S} \right)}`,
  );
  assert.equal(
    results.preds[3].latex,
    String.raw`( p , q ) = \exp \left( - \frac{\Delta_{g} ( p , q )}{\gamma_{g}} - \frac{\Delta_{c} ( p , q )}{\gamma_{c}} \right) , ( 1 )`,
  );

  // Only rapid_formula_pdf.onnx downloaded once; rapid_formula_m.onnx never downloaded!
  assert.deepEqual(requests, ["/models/rapid_formula_pdf.onnx"]);
  console.log("Chrome WASM RapidFormula-PDF parity test PASSED!");
});
