window.probe = (async () => {
  async function bytes(path) {
    return new Uint8Array(await (await fetch(path)).arrayBuffer());
  }
  const { init } = await import("/pdf/index.browser.js");
  const p = await init({ wasmBinary: await bytes("/pdf/pdfium.wasm") });
  p.FPDF_InitLibrary();
  const pdf = await bytes("/demo.pdf");
  const ptr = p.pdfium.wasmExports.malloc(pdf.length);
  p.pdfium.HEAPU8.set(pdf, ptr);
  const doc = p.FPDF_LoadMemDocument(ptr, pdf.length, "");
  if (!doc) throw Error("open PDF");
  const page = p.FPDF_LoadPage(doc, 0);
  if (!page || p.FPDF_GetPageCount(doc) !== 13)
    throw Error("unexpected PDF fixture");
  const bmp = p.FPDFBitmap_Create(320, 416, 0);
  if (!bmp) throw Error("allocate bitmap");
  p.FPDFBitmap_FillRect(bmp, 0, 0, 320, 416, 0xffffffff);
  p.FPDF_RenderPageBitmap(bmp, page, 0, 0, 320, 416, 0, 0);
  const buf = p.FPDFBitmap_GetBuffer(bmp);
  const ink = p.pdfium.HEAPU8.slice(buf, buf + 320 * 416 * 4).filter(
    (v, i) => i % 4 !== 3 && v < 200,
  ).length;
  console.log("PDFium pages", p.FPDF_GetPageCount(doc), "ink channels", ink);
  if (!buf || !ink || ink >= 320 * 416 * 3) throw Error("blank PDF");
  p.FPDFBitmap_Destroy(bmp);
  p.FPDF_ClosePage(page);
  p.FPDF_CloseDocument(doc);
  p.pdfium.wasmExports.free(ptr);
  p.FPDF_DestroyLibrary();

  const wasm = await import("/pkg/wasm_probe.js");
  await wasm.default();
  const engine = await wasm.setup(location.origin + "/ort/");
  const label = "文档识别";
  let detected;
  for (const kind of ["det", "rec"]) {
    const rec = kind === "rec";
    const w = rec ? 192 : 320,
      h = rec ? 48 : 96;
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, w, h);
    if (rec) {
      const [source, x, y, width, height] = detected;
      ctx.drawImage(source, x, y, width, height, 0, 0, w, h);
    } else {
      ctx.fillStyle = "black";
      ctx.font = "56px Microsoft YaHei";
      ctx.textAlign = "center";
      ctx.fillText(label, w / 2, h * 0.76);
    }
    const rgba = ctx.getImageData(0, 0, w, h).data;
    const data = new Float32Array(w * h * 3);
    for (let c = 0; c < 3; c++)
      for (let i = 0; i < w * h; i++) {
        const x = rgba[i * 4 + c] / 255;
        data[c * w * h + i] = rec
          ? 2 * x - 1
          : (x - [0.485, 0.456, 0.406][c]) / [0.229, 0.224, 0.225][c];
      }
    const model = await bytes("/PP-OCRv6_" + kind + "_small.onnx");
    const keys = rec ? await (await fetch("/keys.txt")).text() : "";
    const start = performance.now();
    const result = await engine.infer(model, data, h, w, keys);
    console.log(kind, result, Math.round(performance.now() - start), "ms");
    if (rec) {
      if (result !== label) throw Error(kind + " mismatch");
    } else {
      // Only one horizontal line in the fixture. Expand the shrunken mask.
      const [peak, [l, t, r, b]] = JSON.parse(result);
      if (!(peak > 0.5)) throw Error("missing detection");
      const pad = Math.round((b - t) * 0.45);
      detected = [canvas, l - pad, t - pad, r - l + 2 * pad, b - t + 2 * pad];
    }
  }
})();
