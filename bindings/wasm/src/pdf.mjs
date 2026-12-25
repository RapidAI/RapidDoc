import { init } from "./index.browser.js";
import bind, {
  initialize_pdfium_render,
  PdfDocument,
  finish_document,
} from "./rapiddoc_web_pdf.js";
export async function openPdf() {
  const local = await bind();
  const wasmBinary = new Uint8Array(
    await (
      await fetch(new URL("./pdfium.wasm", import.meta.url))
    ).arrayBuffer(),
  );
  const { pdfium: m } = await init({ wasmBinary });
  const exp = m.wasmExports;
  if (
    exp.memory.buffer !== m.HEAPU8.buffer ||
    exp.memory === local.memory ||
    !(exp.__indirect_function_table instanceof WebAssembly.Table)
  )
    throw Error("PDFium memory/table mismatch");
  const lib = Object.create(m);
  for (const name of [
    "malloc",
    "free",
    "FPDF_InitLibrary",
    "FPDF_LoadMemDocument64",
    "FPDF_GetPageCount",
    "FPDF_LoadPage",
    "FPDFBitmap_Create",
    "FPDFBitmap_FillRect",
    "FPDF_RenderPageBitmap",
    "FPDFBitmap_GetStride",
    "FPDFBitmap_GetHeight",
    "FPDFBitmap_GetBuffer",
    "FPDFBitmap_Destroy",
    "FPDF_ClosePage",
    "FPDF_CloseDocument",
    "FPDF_DestroyLibrary",
  ]) {
    if (typeof exp[name] !== "function") throw Error("Missing " + name);
  }
  lib._malloc = exp.malloc;
  lib._free = exp.free;
  lib.ccall = (name, type, types, args) => {
    // pdfium-render 0.9.4 marshals L,T,R,B, PDFium expects L,R,B,T.
    if (name === "FPDFText_GetCharBox")
      args = [args[0], args[1], args[2], args[4], args[5], args[3]];
    return m.ccall(
      name === "PDFium_Init" ? "FPDF_InitLibrary" : name,
      type,
      types,
      args,
    );
  };
  if (!initialize_pdfium_render(lib, local, false))
    throw Error("PDFium binding failed");
  return {
    open(data, first = 0, last) {
      const doc = new PdfDocument(data, first, last);
      try {
        return {
          count: doc.count(),
          method: (index) => doc.method(index),
          render(index) {
            const png = doc.raster(index);
            return { png, scale: doc.scale() };
          },
          indices: (lane = 0, lanes = 1) => doc.indices(lane, lanes),
          formulaRegions: (index, pixelBboxes, width, height, allowFallback = true) =>
            doc.formula_regions(index, JSON.stringify(pixelBboxes), width, height, allowFallback),
          parsePage: ({ index, scale, regions }, settings, read, assemble) =>
            doc.parse_page(index, scale, JSON.stringify(regions), JSON.stringify(settings), read, assemble),
          close: () => doc.free(),
        };
      } catch (error) {
        doc.free();
        throw error;
      }
    },
    finish(pages, first = pages[0]?.page_idx, end = first + pages.length) {
      if (!Number.isSafeInteger(first) || first < 0 || !Number.isSafeInteger(end) ||
          end > 0xffffffff || first >= end || end - first !== pages.length || pages.length > 1000)
        throw Error("Invalid document page range");
      return JSON.parse(finish_document(JSON.stringify(pages), first, end));
    },
  };
}
