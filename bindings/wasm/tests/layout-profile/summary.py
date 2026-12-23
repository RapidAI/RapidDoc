"""Summarize layout-profile/ runs. Durations are in ms, sizes in bytes."""

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import onnxruntime as ort

root = Path("target")
runs = {
    k: json.loads((root / f"p0-{k}.json").read_text())
    for k in ("base", "ort", "io", "fence", "wasm")
}
base = runs["base"]
print(base["chrome"], base["version"], base["adapter"], base["input"])
for mode, r in runs.items():
    for key in ("model", "input", "scale", "chrome"):
        assert r[key] == base[key], (mode, key)
    if mode != "wasm":
        assert r["hashes"] == [base["hashes"][0]] * 4, mode
        assert r["pages"] == [base["pages"][0]] * 4, mode
    print(
        mode,
        "cold / warm median",
        round(r["runs"][0], 2),
        round(median(r["runs"][1:]), 2),
        r["pages"][0][:12],
    )


def trace(name):
    return [
        json.loads(line.rstrip(","))
        for line in (root / name).read_text(encoding="utf8").splitlines()
        if line.startswith('{"cat"')
    ]


events = trace("p0-ort.log")


# ORT writes device events separately from host events. Only group identical
# launch sequences, never align GPU events to the host by array position.
def rounds(category):
    rows = [x for x in events if x["cat"] == category]
    n, rem = divmod(len(rows), 4)
    assert n and not rem, category
    assert [x["name"] for x in rows] == [x["name"] for x in rows[:n]] * 4
    return [rows[i : i + n] for i in range(n, len(rows), n)]


def ms(rows):
    return round(sum(x["dur"] for x in rows) / 1000, 3)


conv_times = []
for nodes, gpu in zip(rounds("Node"), rounds("Api")):
    cpu = [x for x in nodes if x["args"]["provider"] == "CPUExecutionProvider"]
    print(
        "host",
        len(nodes),
        "CPU",
        len(cpu),
        ms(cpu),
        "readbacks",
        [
            (x["args"]["output_size"], x["dur"] / 1000)
            for x in nodes
            if x["args"]["op_name"] == "MemcpyToHost"
        ],
    )
    programs = Counter()
    for x in gpu:
        programs[x["name"].split("&")[-1]] += x["dur"] / 1000
    conv_times.append(programs["Conv2dMM"])
    print(
        "GPU", len(gpu), ms(gpu), [(k, round(v, 2)) for k, v in programs.most_common(5)]
    )
    print(
        "top",
        [
            (x["name"], x["dur"] / 1000)
            for x in sorted(gpu, key=lambda x: -x["dur"])[:3]
        ],
    )
print("Warm Conv2dMM median per page (ms)", round(median(conv_times), 2))
print(Counter(x["args"]["op_name"] for x in cpu))
for io, fence in zip(runs["io"]["io"][1:], runs["fence"]["io"][1:]):
    print(
        "submit / writes / write bytes",
        io["submits"],
        len(io["writes"]),
        sum(io["writes"]),
        "staging up/down",
        sum(n for src, _, n in io["copies"] if src & 2),
        sum(n for _, dst, n in io["copies"] if dst & 1),
        "map count / first map",
        len(io["maps"]),
        io["maps"][0],
        "separate run first map [bytes, wait, map]",
        fence["maps"][0],
    )

paper = trace("p0-paper.log")
gpu = [x for x in paper if x["cat"] == "Api"]
hosts = [x for x in paper if x["cat"] == "Node"]
cpu = [x for x in hosts if x["args"]["provider"] == "CPUExecutionProvider"]
assert gpu and len([x for x in paper if x["name"] == "model_run"]) == 14
ops, kernels = Counter(), Counter()
for x in gpu:
    name, op, _ = x["name"].rsplit("&", 2)
    ops[op] += x["dur"]
    kernels[name] += x["dur"]
print("paper nodes / CPU count / CPU ms", len(hosts), len(cpu), ms(cpu))
print(
    "GPU events / ms / Conv %",
    len(gpu),
    ms(gpu),
    round(100 * ops["Conv"] / sum(ops.values()), 2),
)
print("operators / nodes (us)", ops.most_common(5), kernels.most_common(5))
print("paper Markdown", hashlib.sha256((root / "p0-paper.md").read_bytes()).hexdigest())

# Native reference only, no SDK or PDF processing included.
model = (
    Path(os.getenv("RAPID_MODELS_DIR", Path.home() / ".cache/rapid_doc/models"))
    / "pp_doclayoutv4.onnx"
)
image = (root / "p0-f32.bin").read_bytes()
assert hashlib.sha256(image).hexdigest() == base["input"]
assert hashlib.sha256(model.read_bytes()).hexdigest() == base["model"]
feeds = dict(
    image=np.frombuffer(image, np.float32).reshape(1, 3, 800, 800),
    im_shape=np.array([[800, 800]], np.float32),
    scale_factor=np.array([base["scale"]], np.float32),
)
options = ort.SessionOptions()
options.log_severity_level = 3
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
times = []
for _ in range(4):
    start = perf_counter()
    session.run(None, feeds)
    times.append(round(1000 * (perf_counter() - start), 2))
print("CPU", ort.__version__, times, median(times[1:]))
