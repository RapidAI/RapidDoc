import { chromium } from "playwright-core";
import { readFile } from "node:fs/promises";
import { resolve, sep } from "node:path";

const browser = await chromium.launch({ channel: "chrome", headless: true });
try {
  const page = await browser.newPage();
  page.on("console", (msg) => console.log(msg.text().slice(0, 300)));
  page.on("pageerror", console.error);
  const origin = "http://localhost";
  const paths = {
    "/ort/": "node_modules/onnxruntime-web/dist",
    "/pdf/": "node_modules/@embedpdf/pdfium/dist",
    "/pkg/": "assets/pkg",
  };
  await page.route("**/*", async (route) => {
    const url = new URL(route.request().url());
    if (url.origin !== origin) return route.abort();
    const path = url.pathname;
    if (path === "/")
      return route.fulfill({
        contentType: "text/html",
        body: "<!doctype html><title>probe</title>",
      });
    if (path === "/demo.pdf")
      return route.fulfill({ path: "../../demo/pdfs/demo1.pdf" });
    if (/^\/(PP-OCRv6_(det|rec)_small\.onnx|keys.txt)$/.test(path))
      return route.fulfill({ path: "assets" + path });
    for (const [prefix, dir] of Object.entries(paths)) {
      if (!path.startsWith(prefix)) continue;
      const file = resolve(dir, path.slice(prefix.length));
      if (file.startsWith(resolve(dir) + sep))
        return route.fulfill({ path: file });
    }
    console.error("unexpected request", path);
    return route.abort();
  });
  await page.goto(origin);
  console.log(browser.version());
  await page.addScriptTag({ content: await readFile("probe.js", "utf8") });
  await page.evaluate(() =>
    Promise.race([
      window.probe,
      new Promise((_, reject) =>
        setTimeout(() => reject(Error("probe timeout")), 60000),
      ),
    ]),
  );
} finally {
  await browser.close();
}
