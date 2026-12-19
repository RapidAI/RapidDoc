"""Prepare the same single-file artifact in memory for each execution provider."""

import onnx


def webgpu_parts(m):
    g = m.graph
    i = next(i for i, n in enumerate(g.node) if n.name.startswith("cross_"))
    feature = g.value_info[0]
    if feature.name != g.node[i - 1].output[0] or feature.name not in g.node[i].input:
        raise ValueError("Unexpected unified encoder boundary")
    parts = []
    for encoder in (True, False):
        part = onnx.ModelProto()
        part.CopyFrom(m)
        p = part.graph
        if encoder:
            del p.node[i:]
            p.output[0].CopyFrom(feature)
        else:
            del p.node[:i]
            p.input[0].CopyFrom(feature)
        del p.value_info[:]
        del p.initializer[:]
        p.initializer.extend(
            w for w in g.initializer if w.name.startswith("encoder_") == encoder
        )
        onnx.checker.check_model(part)
        parts.append(part.SerializeToString())
    return parts
