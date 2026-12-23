const { createHash } = require("node:crypto");
const { RapidDoc } = require(process.env.PDF_NODE_SDK);

async function main() {
  const engine = new RapidDoc({
    progressLogging: false,
    resources: { model_directory: process.env.RAPID_MODELS_DIR, allow_download: false },
    config: {
      device: "cpu", formula_enable: false, table_enable: false,
      layout_config: { docvortex_mode: "off" },
    },
  });
  try {
    for (let i = 0; i < Number(process.argv[3]); i++) {
      const start = process.hrtime.bigint();
      const doc = await engine.parse(process.argv[2]);
      const elapsed = process.hrtime.bigint() - start;
      console.log("PDF", String(elapsed), createHash("sha256").update(doc.markdown).digest("hex"));
    }
  } finally {
    await engine.close();
  }
}
main().catch((error) => { console.error(error); process.exitCode = 1; });
