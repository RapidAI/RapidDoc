// Appended to the built document worker by run.mjs. No inference or network
// model download is needed to verify the complete serialized graph.
import models from "/sdk/models.js";

async function digest(bytes) {
  return new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)).toHex();
}

try {
  const bytes = new Uint8Array(await (await fetch("/model")).arrayBuffer());
  const sha = await digest(bytes);
  if (sha !== models.layout.sha256) throw Error("Wrong layout weights");
  const graph = adaptLayout(bytes, sha);
  if (graph.buffer !== bytes.buffer) throw Error("Full layout model copied");
  const sha256 = await digest(graph);
  // Reference generated with onnx.ModelProto, including the two FP32
  // compatibility casts. See README for the independent Where rewrite.
  if (
    sha256 !==
    "48ef4cf0b90c6f636621d6c6698db1eabed3c9cd83a1f90b97b096ed81a4e7ad"
  )
    throw Error("Unexpected WebGPU layout graph " + sha256);
  postMessage({ sha256 });
} catch (error) {
  postMessage(String(error));
}
