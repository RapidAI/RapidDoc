"""One ONNX file. Store duplicate convolution filters once and expand via constant Gather."""

from pathlib import Path
import sys
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

sys.path.insert(0, str(Path(__file__).resolve().parents[2] /
                       "rapid_doc/model/formula/rapid_formula_self/inference_engine/onnxruntime"))
from rapidformula import compatible_graph, set_metadata

src, out = map(Path, sys.argv[1:3])
model = onnx.load(src)
g = model.graph
prefix = []
saved = 0
for w in list(g.initializer):
    k = w.name
    if (
        k.startswith("encoder_")
        and w.data_type == 3
        and len(w.dims) == 4
        and len(w.raw_data) > 32000
    ):
        a = nh.to_array(w)
        dead = (a == 0).all(axis=(1, 2, 3))
        if dead.sum() < 2:
            continue
        keep = ~dead
        keep[np.flatnonzero(dead)[0]] = True
        idx = keep.cumsum() - 1
        idx[dead] = idx[np.flatnonzero(dead)[0]]
        slim = a[keep]
        assert np.array_equal(slim[idx], a)
        if slim.nbytes + idx.nbytes + 512 >= a.nbytes:
            continue
        saved += a.nbytes - slim.nbytes - idx.nbytes
        w.CopyFrom(nh.from_array(slim, k + "_rows"))
        g.initializer.append(nh.from_array(idx, k + "_indices"))
        prefix.append(h.make_node("Gather", [w.name, k + "_indices"], [k], axis=0))
nodes = prefix + list(g.node)
del g.node[:]
g.node.extend(nodes)
feature = next(n for n in nodes if n.name.startswith("cross_")).input[0]
g.value_info.append(h.make_tensor_value_info(feature, 1, [1, 144, 2048]))
g.name = "RapidFormula_M15343_v1"
if compatible_graph(g):
    set_metadata(model, sys.argv[3] if len(sys.argv) > 3 else "1.0.0")
print("lossless bytes saved", saved, "bytes", model.ByteSize())
onnx.checker.check_model(model)
onnx.save(model, out)
