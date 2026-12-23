// Compile the same fixed-output scenarios as the native integration test.
// The test module stays outside dist and the public wasm-bindgen interface.
import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync } from "node:fs";
import { chromium } from "playwright-core";

mkdirSync("target", { recursive: true });
const output = "target/pdf-flow-test.wasm";
execFileSync("rustc", [
  "--edition=2021", "--target=wasm32-unknown-unknown", "--crate-type=cdylib", "-Cstrip=debuginfo",
  "../../rust/rapiddoc/tests/pdf_flow.rs", "-o", output,
], { stdio: "inherit" });

const browser = await chromium.launch({ channel: "chrome" });
try {
  const page = await browser.newPage();
  await page.evaluate(async (bytes) => {
    const { instance } = await WebAssembly.instantiate(
      Uint8Array.from(atob(bytes), (c) => c.charCodeAt(0)),
    );
    const { replay, begin, deliver } = instance.exports;
    replay();
    begin(1);
    const late = Promise.resolve().then(() => deliver(1));
    begin(2);
    if (await late) throw Error("Accepted stale OCR");
    const result = await Promise.reject(Error("GPU unavailable")).catch(() => deliver(2));
    if (!result || deliver(2)) throw Error("Invalid retry or duplicate OCR");
  }, readFileSync(output).toString("base64"));
  console.log("Chrome WASM PDF flow replay passed");
} finally {
  await browser.close();
}
