import { analyzeImage, createImageAnalyzer } from "../src/index.js";

const bmps = Uint8Array.of(1, 2);
const pdfFormula = { nodes: [], bmps };
const analyzer = createImageAnalyzer();
let requests = 0;

class TestWorker {
  onmessage!: (event: { data: { result: unknown } }) => void;
  postMessage(message: { task: string; pdfFormula?: typeof pdfFormula }) {
    requests++;
    if (message.task === "formula_pdf" && message.pdfFormula !== pdfFormula)
      throw Error("Glyph payload not forwarded");
    this.onmessage({ data: { result: { ok: true } } });
  }
  terminate() {}
}
Object.assign(globalThis, { Worker: TestWorker });

async function rejectsMissingGlyphs(call: Promise<unknown>) {
  try {
    await call;
  } catch (error) {
    if (error instanceof TypeError && error.message.includes("pdfFormula")) return;
    throw error;
  }
  throw Error("Missing glyphs accepted");
}

// @ts-expect-error PDF glyph input is required on the standalone API
await rejectsMissingGlyphs(analyzeImage(bmps, "formula_pdf"));
// @ts-expect-error the reusable analyzer requires the same input
await rejectsMissingGlyphs(analyzer.analyzeImage(bmps, "formula_pdf", {}));
// @ts-expect-error bitmap data must be bytes
await rejectsMissingGlyphs(analyzeImage(bmps, "formula_pdf", { pdfFormula: { nodes: [], bmps: [] } }));

await analyzeImage(bmps, "formula_pdf", { pdfFormula, webgpu: "off" });
await analyzer.analyzeImage(bmps, "formula_pdf", { pdfFormula });
await analyzeImage(bmps, "formula");
await analyzer.analyzeImage(bmps, "orientation");
analyzer.dispose();
if (requests !== 4) throw Error("Unexpected number of worker requests");
