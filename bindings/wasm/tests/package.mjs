import { execFileSync } from "node:child_process";
import assert from "node:assert/strict";
import {
  mkdirSync,
  readFileSync,
  copyFileSync,
  mkdtempSync,
  writeFileSync,
} from "node:fs";
import { resolve } from "node:path";

mkdirSync("target", { recursive: true });
const staging = mkdtempSync(resolve("target/site-"));
const release = process.argv.includes("--release");
const source = release ? resolve("target/release-site") : process.cwd();
const manifest = JSON.parse(readFileSync("package.json", "utf8"));
execFileSync("python", ["build/notices.py"], { stdio: "inherit" });
const names = ["LICENSE", "README.md", "package.json", ...manifest.files];
if (release)
  for (const name of names.filter((n) => !n.startsWith("dist/")))
    copyFileSync(name, resolve(source, name));
const npm = (...args) =>
  execFileSync(process.execPath, [process.env.npm_execpath, ...args], {
    encoding: "utf8",
    cwd: source,
  });
const [pack] = JSON.parse(
  npm(
    "pack",
    "--offline",
    "--json",
    "--ignore-scripts",
    "--pack-destination",
    staging,
  ),
);
assert.equal(pack.name, manifest.name);
assert.equal(pack.version, manifest.version);
assert.equal(manifest.license, "Apache-2.0");
assert.equal(manifest.private, true);
assert.deepEqual(pack.files.map((f) => f.path).sort(), names.sort());
for (const name of names)
  assert.match(
    name,
    /^(?:package\.json|README\.md|LICENSE|THIRD_PARTY_NOTICES\.txt|components\.json|dist\/(?:web\/|ort\/|pdf\/)?[\w.-]+\.(?:m?js|wasm|d\.ts))$/,
  );
writeFileSync(
  resolve(staging, "package.json"),
  JSON.stringify({ private: true, type: "module" }),
);
npm(
  "install",
  "--prefix",
  staging,
  "--offline",
  "--ignore-scripts",
  "--no-audit",
  "--no-fund",
  resolve(staging, pack.filename),
);
const installed = resolve(staging, "node_modules", pack.name);
for (const name of names)
  assert(
    readFileSync(resolve(source, name)).equals(
      readFileSync(resolve(installed, name)),
    ),
    name,
  );
writeFileSync(resolve(staging, "empty.d.ts"), "");
writeFileSync(
  resolve(staging, "consumer.ts"),
  `
import {createEngine,parsePdfPages,analyzeImage} from "${pack.name}";
const engine=createEngine()
analyzeImage(new Uint8Array(),'table').then(t=>t.cell_bboxes[0]?.length)
engine.parse(new Uint8Array()).then(d=>d.markdown)
for await(const p of parsePdfPages(new Uint8Array()))p.document.assets.get("image.png")
`,
);
execFileSync(
  process.execPath,
  [
    resolve("node_modules/typescript/bin/tsc"),
    "--strict",
    "--noEmit",
    "--target",
    "ES2022",
    "--module",
    "NodeNext",
    "--types",
    "./empty.d.ts",
    "consumer.ts",
  ],
  { cwd: staging, stdio: "inherit" },
);
execFileSync(
  process.execPath,
  ["tests/browser.mjs", resolve(staging, "node_modules", pack.name, "dist")],
  { stdio: "inherit" },
);

const record = {
  name: pack.name,
  version: pack.version,
  integrity: pack.integrity,
  files: names.length,
  dir: installed,
  archive: resolve(staging, pack.filename),
};
writeFileSync(
  "target/" + (release ? "release" : "dev") + "-pack.json",
  JSON.stringify(record),
);
console.log(pack.name, pack.version, names.length, "verified files");
