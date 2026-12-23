import hashlib
import sys
import time
from pathlib import Path

from rapid_doc_rust import RapidDoc

engine = RapidDoc(
    formula_enable=False,
    table_enable=False,
    layout_config={"docvortex_mode": "off"},
)
path = Path(sys.argv[1])
for _ in range(int(sys.argv[2])):
    start = time.perf_counter_ns()
    doc = engine(path)
    elapsed = time.perf_counter_ns() - start
    print("PDF", elapsed, hashlib.sha256(doc.markdown.encode()).hexdigest(), flush=True)
    del doc
