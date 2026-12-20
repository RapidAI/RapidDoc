import { chromium } from "playwright-core";
import { fileURLToPath } from "node:url";

const dir = new URL("../../target/wasm-deps/", import.meta.url);
const browser = await chromium.launch({ channel: "chrome" });
try {
  for (const name of ["seal", "geos", "office"]) {
    if (process.argv.length > 2 && !process.argv.slice(2).includes(name))
      continue;
    const page = await browser.newPage();
    const stem =
      name === "office"
        ? "build/wasm32-unknown-emscripten/debug/office"
        : name === "geos"
          ? "geometry"
          : name;
    await page.route("**/*", (route) => {
      const url = new URL(route.request().url());
      if (url.origin !== "http://localhost") return route.abort();
      if (url.pathname === "/")
        return route.fulfill({
          contentType: "text/html",
          body: "<!doctype html><title>WASM</title>",
        });
      for (const ext of [".js", ".wasm"]) {
        if (url.pathname === "/" + stem.split("/").pop() + ext) {
          return route.fulfill({
            path: fileURLToPath(new URL(stem + ext, dir)),
          });
        }
      }
      return route.abort();
    });
    await page.goto("http://localhost/");
    page.on("console", (msg) => console.log(msg.text().slice(0, 300)));
    const done = new Promise((resolve, reject) => {
      page.on("pageerror", reject);
      page.on("console", (msg) => {
        if (msg.text().startsWith(name.toUpperCase() + " OK")) resolve();
      });
    });
    let timer;
    try {
      await Promise.race([
        done,
        page
          .addScriptTag({ url: "/" + stem.split("/").pop() + ".js" })
          .then(() => done),
        new Promise((_, reject) => {
          timer = setTimeout(() => reject(Error(name + " timeout")), 45000);
        }),
      ]);
    } finally {
      clearTimeout(timer);
      await page.close();
    }
  }
} finally {
  await browser.close();
}
