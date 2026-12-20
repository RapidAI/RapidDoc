import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";

const json = (path) => JSON.parse(readFileSync(path, "utf8"));
const git = (...args) => execFileSync("git", args, { encoding: "utf8" }).trim();
const manifest = json("package.json");
const pack = json("target/release-pack.json");
const run = json("target/preview-chrome.json");
const expectedTag = "wasm-v" + manifest.version;
const integrity =
  "sha512-" +
  createHash("sha512").update(readFileSync(pack.archive)).digest("base64");
assert.equal(manifest.name, "rapiddoc-wasm");
assert.notEqual(manifest.name, json("../node/package.json").name);
assert.match(manifest.version, /^\d+\.\d+\.\d+(?:-[a-z]+\.\d+)?$/);
assert.equal(manifest.private, true);
assert.equal(pack.name, manifest.name);
assert.equal(pack.version, manifest.version);
assert.equal(pack.integrity, integrity);
assert.equal(run.integrity, integrity);
assert.equal(run.rollback, true);
assert.equal(pack.files, manifest.files.length + 3);
assert.equal(json("package-lock.json").version, manifest.version);
function validate(tag, source, head, resolve) {
  assert.equal(tag, expectedTag);
  assert.match(source, /^[0-9a-f]{40}$/);
  assert.equal(head, source);
  assert.equal(resolve("refs/tags/" + expectedTag + "^{commit}"), head);
}
if (process.argv.includes("--self-test")) {
  const a = "1".repeat(40),
    b = "2".repeat(40);
  validate(expectedTag, a, a, () => a);
  for (const t of [
    "v" + manifest.version,
    "sdk-v" + manifest.version,
    "wasm-v0.0.0",
    "",
  ])
    assert.throws(() => validate(t, a, a, () => a));
  assert.throws(() => validate(expectedTag, b, a, () => a));
  assert.throws(() => validate(expectedTag, a, a, () => b));
  console.log(
    "Local tarball and candidate guard tests passed. No release tag created.",
  );
} else {
  const head = git("rev-parse", "HEAD");
  validate(process.env.WASM_TAG, process.env.WASM_SOURCE, head, (ref) =>
    git("rev-parse", "--verify", ref),
  );
  assert.equal(
    git("status", "--porcelain", "--untracked-files=normal", "--", ":/"),
    "",
    "Uncommitted source changes",
  );
  assert.equal(git("rev-parse", "--show-prefix"), "bindings/wasm/");
  console.log({ tag: expectedTag, head, integrity, upload: false });
}
