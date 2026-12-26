import { openPdf } from "./pdf.mjs";
import { openOcr } from "../ocr-engine.js";
let pdf, ocr, layout;
self.onmessage = async ({
  data: { bytes, first = 0, last, base, webgpu, regions, collectDocument },
}) => {
  let doc, analyzer;
  try {
    if (
      !Number.isSafeInteger(first) ||
      first < 0 ||
      (last !== undefined &&
        (!Number.isSafeInteger(last) || last <= first || last > 0xffffffff)) ||
      first > 0xffffffff
    )
      throw Error("Invalid page range");
    if (
      !(bytes instanceof Uint8Array) ||
      !bytes.length ||
      bytes.length > 64000000
    )
      throw Error("Invalid PDF input");
    const engine = await (pdf ??= openPdf());
    doc = engine.open(bytes, first, last);
    const { count } = doc;
    const formulaPdfOnly = Boolean(regions?.formulaPdfOnly);
    const formulaPdfFastpath = formulaPdfOnly || regions?.formulaPdfFastpath !== false;
    const effectiveRegions = regions
      ? { ...regions, ...(formulaPdfOnly ? { formula: true } : {}) }
      : undefined;
    let pdfFormulaUnavailable = false;
    // Streaming consumers never retain a previous page. Whole-document output
    // needs only the middle trees, never PNG buffers or model results.
    const pages = collectDocument ? [] : undefined;
    for (const i of doc.indices()) {
      const { png, scale } = doc.render(i);
      async function read(crop = png) {
        return (await (ocr ??= openOcr(true, webgpu)))(crop, base, (progress) => postMessage({ progress }));
      }
      const model = await (layout ??= import("../layout-engine.mjs").then(
        (m) => m.openLayout(base, (progress) => postMessage({ progress })),
      ));
      const info = await model.analyze(png);
      if (info.turns) throw Error("Unsupported automatic page rotation");
      const request = { ...info, index: i, scale };
      const regionByOrder = new Map(
        (info.regions ?? []).map((r) => [r.order, r]),
      );
      async function execute(jobs, assets) {
        const results = new Array(jobs.length).fill(null);
        const pdfCandidates = [];
        if (formulaPdfFastpath && !pdfFormulaUnavailable && doc.method(i) === "txt") {
          for (let j = 0; j < jobs.length; j++) {
            const job = jobs[j];
            if (job.kind === "formula" && !job.previous) {
              const region = regionByOrder.get(job.order);
              const coord = region?.coordinate ?? job.bbox;
              if (Array.isArray(coord) && coord.length >= 4) {
                pdfCandidates.push({ index: j, bbox: coord.slice(0, 4) });
              }
            }
          }
        }
        const pdfResolved = new Set();
        if (pdfCandidates.length) {
          let extracted;
          try {
            extracted = doc.formulaRegions(
              i,
              pdfCandidates.map((c) => c.bbox),
              info.width,
              info.height,
              !formulaPdfOnly,
            );
          } catch (error) {
            if (formulaPdfOnly) throw error;
            console.warn("RapidFormula-PDF extraction failed", i, error?.message ?? error);
          }
          if (extracted?.meta?.born_digital) {
            for (let k = 0; k < pdfCandidates.length; k++) {
              const { index: jobIdx } = pdfCandidates[k];
              const region = extracted.meta.regions[k];
              if (!region || region.skip_reason) continue;
              const bmps = extracted.bmps.subarray(
                region.bmp_offset,
                region.bmp_offset + region.bmp_len,
              );
              try {
                analyzer ??= (await import("../index.js")).createImageAnalyzer({ webgpu });
                const pred = await analyzer.analyzeImage(bmps, "formula_pdf", {
                  modelBaseUrl: base,
                  pdfFormula: { nodes: region.nodes, bmps, pdfOnly: formulaPdfOnly },
                  onProgress: (progress) => postMessage({ progress }),
                });
                if (pred?.ok && pred.latex) {
                  results[jobIdx] = [pred.latex];
                  pdfResolved.add(jobIdx);
                }
              } catch (error) {
                if (
                  !formulaPdfOnly &&
                  (error?.code === "download_failed" || error?.code === "integrity_failed")
                ) {
                  pdfFormulaUnavailable = true;
                  console.warn("RapidFormula-PDF unavailable, falling back to visual model", error.message);
                  break;
                }
                if (formulaPdfOnly) {
                  if (error?.code !== "runtime_error") throw error;
                  console.warn("RapidFormula-PDF failed", jobs[jobIdx].order, error.message);
                  break;
                }
                console.warn("RapidFormula-PDF inference failed", jobs[jobIdx].order, error?.message ?? error);
              }
            }
          }
        }
        for (let j = 0; j < jobs.length; j++) {
          if (pdfResolved.has(j)) continue;
          const job = jobs[j];
          if (job.kind === "formula" && formulaPdfOnly) {
            results[j] = [""];
            continue;
          }
          const crop = assets.get(job.id);
          try {
            if (job.kind === "ocr") {
              results[j] = (await read(crop)).content_list_json;
            } else {
              analyzer ??= (await import("../index.js")).createImageAnalyzer({ webgpu });
              results[j] = await analyzer.analyzeImage(crop, job.kind, {
                modelBaseUrl: base, tableTokens: job.tokens,
                onProgress: (progress) => postMessage({ progress }),
              });
            }
          } catch (error) {
            if (error.code !== "runtime_error") throw error;
            console.warn("Region inference failed", job.order, error.message);
            results[j] = null;
          }
        }
        return results;
      }
      let completed;
      const result = await doc.parsePage(
        request, effectiveRegions ?? { table: true },
        async () => (await read()).content_list_json,
        async (input, plan) => {
          completed ??= effectiveRegions
            ? await model.recognizeRegions(png, request, input, plan, execute)
            : { region_results: plan.html };
          return model.exportPage(png, { ...request, ...input, ...completed });
        },
      );
      const page = { index: i, ...result, layout: info };
      if (pages) {
        const middle = page.document.middle_json;
        if (middle.length !== 1 || middle[0].page_idx !== i)
          throw Error("Invalid assembled PDF page");
        pages.push(middle[0]);
      }
      postMessage(
        { page },
        [...page.document.assets.values()].map((bytes) => bytes.buffer),
      );
      // Backpressure keeps at most one page in flight.
      await new Promise((resolve) => (self.onmessage = resolve));
      self.onmessage = handle;
    }
    if (layout) await (await layout).release();
    doc.close();
    doc = undefined;
    const document = pages && engine.finish(pages, first, last ?? count);
    postMessage({ done: true, document });
  } catch (e) {
    postMessage({
      error: String(e?.message ?? e),
      code: e?.code ?? "pdf_error",
    });
  } finally {
    analyzer?.dispose();
    doc?.close();
  }
};
const handle = self.onmessage;
