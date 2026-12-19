"""Run one persistent CPU decoder in a chosen Python environment.

The child uses only numpy and onnxruntime. Graph bytes and tensors go through
private pipes. Never load model-supplied paths or use pickle for IPC.
"""

from pathlib import Path
import struct
import subprocess
import sys
import threading
import weakref
import numpy as np

DIM = (1, 144, 2048)
SIZE = struct.Struct("<I")


def _read(stream, n):
    data = stream.read(n)
    if len(data) != n:
        raise RuntimeError("Formula decoder worker exited unexpectedly")
    return data


def _child():
    import onnxruntime as ort

    inp, out = sys.stdin.buffer, sys.stdout.buffer
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(sys.argv[1])
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    so.add_session_config_entry("session.intra_op.allow_spinning", sys.argv[2])
    if len(sys.argv) > 3:
        so.register_custom_ops_library(sys.argv[3])
    model = _read(inp, SIZE.unpack(_read(inp, 4))[0])
    decoder = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
    del model
    key = decoder.get_inputs()[0].name
    out.write((ort.__version__ + "\n").encode())
    out.flush()
    while True:
        data = inp.read(4 * np.prod(DIM))
        if not data:
            return
        y = decoder.run(None, {key: np.frombuffer(data, dtype="<f4").reshape(DIM)})[0]
        out.write(SIZE.pack(y.size))
        out.write(np.asarray(y, dtype="<i8").tobytes())
        out.flush()


def _stop(proc):
    if proc.stdin:
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    proc.stdout.close()


class DecoderWorker:
    def __init__(self, python, graph, threads, spinning=False, head=None):
        self.lock = threading.Lock()
        self.process = subprocess.Popen(
            [
                str(Path(python).absolute()),
                "-I",
                str(Path(__file__).resolve()),
                str(threads),
                "1" if spinning else "0",
                *([head] if head else []),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.close = weakref.finalize(self, _stop, self.process)
        try:
            self.process.stdin.write(SIZE.pack(len(graph)))
            self.process.stdin.write(graph)
            self.process.stdin.flush()
            self.version = self.process.stdout.readline(100).decode().strip()
            if not self.version:
                raise RuntimeError("Formula decoder failed to initialize")
        except BaseException:
            self.close()
            raise

    def __call__(self, features):
        if features.shape != DIM:
            raise ValueError("Unexpected encoder shape")
        with self.lock:
            self.process.stdin.write(np.asarray(features, dtype="<f4").tobytes())
            self.process.stdin.flush()
            n = SIZE.unpack(_read(self.process.stdout, 4))[0]
            if not 1 <= n <= 2561:
                raise RuntimeError("Invalid formula output length")
            return [
                np.frombuffer(_read(self.process.stdout, 8 * n), dtype="<i8").reshape(
                    1, n
                )
            ]


if __name__ == "__main__":
    _child()
