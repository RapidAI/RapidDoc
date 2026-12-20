// Internal page inspector. No implicit PDF fallback in the public parse API.
import { openPdf } from "./pdf.mjs";
import { openOcr } from "../ocr-engine.js";
let pdf, ocr, layout;
self.onmessage = async ({
  data: { bytes, first = 0, last, base, exportPage },
}) => {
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
    const { count, classification } = engine.classify(bytes, first, last);
    for (let i = first; i < (last ?? count); i++) {
      const method = classification.methods[i - first];
      const page = { index: i, method };
      const png =
        method === "ocr" || exportPage ? engine.raster(bytes, i) : null;
      if (method === "ocr") {
        page.ocr = await (
          await (ocr ??= openOcr())
        )(png, base, (progress) => postMessage({ progress }));
      } else if (!exportPage) page.evidence = engine.evidence(bytes, i);
      if (exportPage) {
        const model = await (layout ??= import("../layout-engine.mjs").then(
          (m) => m.openLayout(base, (progress) => postMessage({ progress })),
        ));
        const info = await model.analyze(png);
        if (info.turns) throw Error("Unsupported automatic page rotation");
        const request = {
          ...info,
          index: i,
          scale: engine.scale(),
          lines: page.ocr?.content_list_json,
        };
        if (method === "txt") {
          const { native, tables } = engine.analyzePage(bytes, i, request.scale, info.regions);
          request.native = native;
          request.region_results = Object.fromEntries(
            Object.entries(tables).map(([order, table]) => [order, table.html]),
          );
        }
        page.document = model.exportPage(png, request);
        page.layout = info;
        delete page.ocr;
      }
      postMessage(
        { page },
        page.document
          ? [...page.document.assets.values()].map((bytes) => bytes.buffer)
          : [],
      );
      // Backpressure keeps at most one page in flight.
      await new Promise((resolve) => (self.onmessage = resolve));
      self.onmessage = handle;
    }
    if (layout) await (await layout).release();
    postMessage({ done: true, count, memory: engine.bytes() });
  } catch (e) {
    postMessage({
      error: String(e?.message ?? e),
      code: e?.code ?? "pdf_error",
    });
  }
};
const handle = self.onmessage;
