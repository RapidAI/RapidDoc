import { init } from "./index.browser.js";
import bind, {
  initialize_pdfium_render,
  preview,
  classify,
  evidence,
  raster,
  last_scale,
  text_page,
  analyze_page,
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
    scale: last_scale,
    analyzePage: (data, i, scale, regions, tables = true) =>
      JSON.parse(analyze_page(data, i, scale, JSON.stringify(regions), tables)),
    finish: (pages) => JSON.parse(finish_document(JSON.stringify(pages))),
    native: (data, i) => JSON.parse(text_page(data, i)),
    preview: (data) => JSON.parse(preview(data)),
    classify: (data, first, last) => JSON.parse(classify(data, first, last)),
    evidence: (data, page) => JSON.parse(evidence(data, page)),
    raster,
    bytes: () => exp.memory.buffer.byteLength + local.memory.buffer.byteLength,
  };
}
