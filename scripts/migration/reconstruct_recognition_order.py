"""Reconstruct missing OCR order inputs using independent NumPy runs.

These are new, deterministic cases, not copies of the original migration corpus.
Never replace an existing reference. Run with the reference NumPy installation.
"""
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def generate_cases():
    rng = np.random.default_rng(824)
    for count in (0, 1, 2, 6, 7, 8, 14, 16, 17, 32, 63, 64, 127, 128, 255, 256, 257, 511, 1000):
        for trial in range(12):
            widths = rng.choice([12, 24, 36, 72, 159, 160, 161, 280, 320, 321], count)
            if trial == 0:
                widths.sort()
            elif trial == 1:
                widths.fill(24)
            elif trial % 2:
                widths = rng.integers(5, 500, count)
            ratios = widths / 24
            order = np.argsort(ratios)
            # Each 320-pixel width group is padded in batches of up to six.
            batches = []
            for _, group in itertools.groupby(order.tolist(), key=lambda i: (int(widths[i]) + 159) // 160):
                items = list(group)
                for start in range(0, len(items), 6):
                    indices = items[start:start + 6]
                    batches.append(dict(indices=indices, width=max(320, 2 * int(max(widths[indices])))))
            yield dict(values=ratios.tolist(), indices=order.tolist(), sizes=[[w, 24] for w in widths.tolist()],
                       batches=batches)


def main():
    out = Path(__file__).resolve().parents[2] / "build" / "migration"
    out.mkdir(parents=True, exist_ok=True)
    native = out / "recognition-tie-order.json"
    scalar = out / "recognition-scalar-order-x86v3-disabled.json"
    if native.exists() or scalar.exists():
        raise FileExistsError("Existing reference preserved")
    cases = list(generate_cases())
    program = """
import json, sys
import numpy as np
features = np._core._multiarray_umath.__cpu_features__
assert not any(features.get(key) for key in ('X86_V3', 'X86_V4', 'AVX512_SKX'))
print(json.dumps([np.argsort(np.array(v, dtype=float)).tolist() for v in json.load(sys.stdin)]))
"""
    env = dict(os.environ, NPY_DISABLE_CPU_FEATURES="X86_V4,X86_V3,AVX512F,AVX2,FMA3")
    result = subprocess.run([sys.executable, "-c", program], check=True, env=env, text=True,
                            input=json.dumps([c["values"] for c in cases]), stdout=subprocess.PIPE)
    orders = json.loads(result.stdout)
    assert len(orders) == len(cases) and any(c["indices"] != s for c, s in zip(cases, orders))
    metadata = dict(origin="reconstructed", seed=824, numpy=np.__version__)
    for path, payload in [(native, dict(cases=cases)), (scalar, dict(indices=orders))]:
        with path.open("x", encoding="utf-8") as stream:
            json.dump({**metadata, **payload}, stream)
    print(len(cases), "new NumPy references", np.__version__)


if __name__ == "__main__":
    main()
