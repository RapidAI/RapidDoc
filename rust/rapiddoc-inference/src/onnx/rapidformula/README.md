# RapidFormula graph templates

These protobuf files describe the fixed 15,343-token export. Rust embeds them at build time. They contain graph structure and static constants. The verified ONNX export supplies model parameters at runtime.

| File | Encoding | Consumer |
| --- | --- | --- |
| `encoder.pb` | ONNX GraphProto | `split(compact=true)` replaces encoder nodes and appends constants. |
| `cpu.pb` | ONNX ModelProto | CPU decoder, selected by size 1. |
| `0.pb` | ONNX ModelProto | Cross-attention projections from encoder features. |
| `128.pb`, `512.pb`, `2565.pb` | ONNX ModelProto | Decoder blocks for increasing cache capacities. |

When updating the export, regenerate the templates from the matching graph transformations. Keep the encoder fragment as a GraphProto. For decoder graphs, store each parameter lookup key in TensorProto.doc_string (field 12) and preserve literal constants. The loader in `../rapidformula.rs` consumes these keys, restores packed or original tensors and builds the session in memory. The repository does not include a standalone exporter for the original transformations.

Run `cargo test --locked -p rapiddoc-inference --lib templates_keep_their_graph_and_parameter_contracts` to check protobuf framing, node counts and parameter slots. Review any count changes against the export. Compare decoded token sequences on CPU and CUDA before replacing the files. Structural checks alone cannot verify recognition accuracy.
