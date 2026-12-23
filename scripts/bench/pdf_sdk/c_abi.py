"""Time the C ABI through ctypes, including response decoding."""

import ctypes as c
import hashlib
import json
import os
import sys
import time


class Bytes(c.Structure):
    _fields_ = [("data", c.c_void_p), ("length", c.c_size_t)]


class Response(c.Structure):
    _fields_ = [("status", c.c_int32), ("json", Bytes)]


lib = c.CDLL(os.environ["RAPIDDOC_NATIVE_LIBRARY"])
lib.rd_invoke.restype = c.POINTER(Response)
lib.rd_invoke.argtypes = [
    c.c_uint64,
    c.c_uint32,
    c.c_char_p,
    c.c_size_t,
    c.c_char_p,
    c.c_size_t,
    c.c_void_p,
    c.c_void_p,
]
lib.rd_response_free.argtypes = [c.POINTER(Response)]
lib.rd_response_free.restype = None


def invoke(handle, op, data=b"", options=b"{}"):
    ptr = lib.rd_invoke(handle, op, data, len(data), options, len(options), None, None)
    try:
        buf = ptr.contents.json
        value = json.loads(c.string_at(buf.data, buf.length))
        if ptr.contents.status:
            raise RuntimeError(value)
        return value
    finally:
        lib.rd_response_free(ptr)


cfg = dict(
    device="cpu",
    formula_enable=False,
    table_enable=False,
    layout_config={"docvortex_mode": "off"},
)
resources = dict(
    model_directory=os.environ["RAPID_MODELS_DIR"],
    allow_download=False,
    bundle_dirs=[os.path.dirname(os.environ["RAPIDDOC_NATIVE_LIBRARY"])],
)
handle = invoke(0, 0, json.dumps(cfg).encode(), json.dumps(resources).encode())[
    "handle"
]
try:
    for _ in range(int(sys.argv[2])):
        start = time.perf_counter_ns()
        doc = invoke(handle, 1, sys.argv[1].encode())
        elapsed = time.perf_counter_ns() - start
        print(
            "PDF",
            elapsed,
            hashlib.sha256(doc["markdown"].encode()).hexdigest(),
            flush=True,
        )
        del doc
finally:
    invoke(handle, 4)
