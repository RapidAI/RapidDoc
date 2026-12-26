"""Python binding for the optional RapidFormula-M CUDA graph decoder."""

import ctypes as ct
import os
from pathlib import Path
import threading
import weakref

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h, numpy_helper as nh

_PREFIX = "step_decoder_model_decoder_"
_FLOAT_PTR = ct.POINTER(ct.c_float)


def _projector(weights):
    """Prepare the 12 cross-attention K/V tensors once per formula."""
    nodes, initializers, outputs = [], [], []
    shape = "head_shape"
    initializers.append(nh.from_array(np.array([144, 16, 32], np.int64), shape))

    def linear(source, index, bias):
        name = f"cross_onnx::MatMul_{index}"
        target = f"proj_{index}"
        for key in (name, bias):
            initializers.append(
                nh.from_array(weights[key].astype(np.float32, copy=False), key)
            )
        nodes.append(h.make_node("MatMul", [source, name], [target + "_mm"]))
        nodes.append(h.make_node("Add", [target + "_mm", bias], [target]))
        return target

    x = linear("features", 266, "cross_enc_to_dec_proj_bias")
    for i in range(12):
        bias = f"cross_decoder_model_decoder_layers_{i//2}_encoder_attn_{'kv'[i%2]}_proj_bias"
        y = linear(x, 267 + i, bias)
        nodes.append(h.make_node("Reshape", [y, shape], [y + "_heads"]))
        nodes.append(
            h.make_node("Transpose", [y + "_heads"], [y + "_out"], perm=[1, 0, 2])
        )
        outputs.append(h.make_tensor_value_info(y + "_out", 1, [16, 144, 32]))
    inputs = [h.make_tensor_value_info("features", 1, [144, 2048])]
    graph = h.make_graph(nodes, "CrossAttention", inputs, outputs, initializers)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 20)], ir_version=10)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    cuda = {"use_tf32": "0", "cudnn_conv_algo_search": "HEURISTIC", "device_id": 0}
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=[("CUDAExecutionProvider", cuda)]
    )
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("RapidFormula-M cross-attention requires CUDA")
    return session


def _pack(w):
    """Fixed ABI order shared with rust/rapiddoc-inference/native/rapidformula_cuda.cu."""
    arrays = []

    def put(a, size):
        if a.size != size:
            raise ValueError("Unexpected RapidFormula-M tensor size")
        arrays.append(np.ascontiguousarray(a, dtype=np.float32))

    def norm(name):
        for suffix in ("weight", "bias"):
            put(w[name + "_" + suffix], 512)

    norm(_PREFIX + "layernorm_embedding")
    names = (
        "self_attn_out_proj",
        "encoder_attn_q_proj",
        "encoder_attn_out_proj",
        "fc1",
        "fc2",
    )
    for i in range(6):
        p = f"{_PREFIX}layers_{i}_"
        for j, kind in enumerate(("self_attn", "encoder_attn", "final")):
            norm(p + kind + "_layer_norm")
            if j == 0:
                qkv = [w[f"step_onnx::MatMul_{667 + 8*i + k}_half"] for k in range(3)]
                put(np.concatenate(qkv, axis=1), 512 * 1536)
                put(
                    np.concatenate([w[p + f"self_attn_{c}_proj_bias"] for c in "qkv"]),
                    1536,
                )
            for k in ((0,), (1, 2), (3, 4))[j]:
                put(
                    w[f"step_onnx::MatMul_{670 + 8*i + k}_half"],
                    512 * (2048 if k >= 3 else 512),
                )
                put(w[p + names[k] + "_bias"], 2048 if k == 3 else 512)
    norm(_PREFIX + "layer_norm")
    put(w["step_onnx::MatMul_715_half"], 512 * 15343)
    put(w["draft_token.weight"][w["draft_map"]], 15343 * 64)
    for i, rows, cols in ((0, 576, 384), (2, 384, 2048)):
        put(w[f"draft_net.{i}.weight"].T, rows * cols)
        put(w[f"draft_net.{i}.bias"], cols)
    return arrays


def _stop(history, iteration, prev_len=0, table=None):
    n = len(history)
    if history[-1] == 2 or n >= 2561:
        return True
    for span, start, end in ((96, 1, 16), (224, 17, 128)):
        if span == 224 and (n < 242 or iteration % 6):
            continue
        for k in range(start, min(end, n - span) + 1):
            if (
                history[-1] == history[-1 - k]
                and history[-span:] == history[-span - k : -k]
            ):
                return True
    pos = n - 1
    prev_pos = max(prev_len - 1, 0)
    if table is not None and pos >= 512 and (pos // 256) > (prev_pos // 256):
        from rapid_doc.model.formula.fix_utils import (
            REPEAT_HISTORY,
            has_repeating_tail,
            is_quad_spacing_loop,
        )

        checkpoint = (pos // 256) * 256
        window = [int(table[t]) for t in history[max(1, checkpoint + 1 - REPEAT_HISTORY) : checkpoint + 1]]
        recent = window[-256:]
        if checkpoint % 512 == 0:
            if any(recent[p:] == recent[:-p] for p in range(1, 33)):
                return True
        elif is_quad_spacing_loop(recent):
            return True
        if checkpoint >= 768 and has_repeating_tail(window):
            return True
    return False


def _cuda_batch_width():
    value = os.environ.get("RAPIDDOC_FORMULA_CUDA_BATCH", "8")
    if value not in ("1", "2", "4", "8", "16", "32"):
        raise ValueError("RAPIDDOC_FORMULA_CUDA_BATCH must be 1, 2, 4, 8, 16 or 32")
    return int(value)


class CudaDecoder:
    """Single-owner decoder. Each call starts at offset zero with a fresh KV history."""

    def __init__(self, decoder, library):
        if not Path(library).is_absolute():
            raise ValueError("RAPIDDOC_RAPIDFORMULA_CUDA_LIBRARY must be an absolute path")
        self._lib = lib = ct.CDLL(str(Path(library).resolve(strict=True)))
        create = lib.rapidformula_cuda_create_v1
        create.argtypes = [
            ct.POINTER(ct.c_void_p),
            ct.POINTER(_FLOAT_PTR),
            ct.POINTER(ct.c_size_t),
            ct.c_size_t,
        ]
        create.restype = ct.c_int
        self._step = lib.rapidformula_cuda_step_v1
        self._step.argtypes = [
            ct.c_void_p,
            _FLOAT_PTR,
            _FLOAT_PTR,
            ct.c_int,
            ct.POINTER(ct.c_int),
        ]
        self._step.restype = ct.c_int
        destroy = lib.rapidformula_cuda_destroy_v1
        destroy.argtypes = [ct.c_void_p]
        destroy.restype = None
        model = onnx.load_from_string(decoder)
        w = {t.name: nh.to_array(t) for t in model.graph.initializer}
        self._cross = _projector(w)
        self._tokens = w[_PREFIX + "embed_tokens_weight_half"].astype(
            "f4"
        ) * np.float32(512**0.5)
        self._positions = w[_PREFIX + "embed_positions_weight_half"].astype("f4")
        self._table = w["table"]
        self._draft = w["draft_local"]
        self._batch = getattr(lib, "rapidformula_cuda_batch_v1", None)
        if self._batch is not None:
            self._batch.argtypes = [
                ct.c_void_p, ct.POINTER(_FLOAT_PTR), ct.c_int, ct.c_int,
                _FLOAT_PTR, _FLOAT_PTR, ct.POINTER(ct.c_int64),
                ct.POINTER(ct.c_int32), ct.POINTER(ct.c_int32),
            ]
            self._batch.restype = ct.c_int
            if (self._tokens.shape != (15343, 512) or self._positions.shape != (2562, 512)
                    or self._draft.shape != (512,) or self._table.shape != (15343,)):
                raise ValueError("Invalid RapidFormula-M CUDA batch tables")
            self._tokens = np.ascontiguousarray(self._tokens)
            self._positions = np.ascontiguousarray(self._positions)
            self._draft = np.ascontiguousarray(self._draft, dtype=np.int64)
        self._lock = threading.Lock()
        arrays = _pack(w)
        count = len(arrays)
        pointers = (_FLOAT_PTR * count)(*(a.ctypes.data_as(_FLOAT_PTR) for a in arrays))
        sizes = (ct.c_size_t * count)(*(a.size for a in arrays))
        self._ptr = ct.c_void_p()
        status = create(ct.byref(self._ptr), pointers, sizes, count)
        if status or not self._ptr:
            raise RuntimeError(f"RapidFormula-M CUDA initialization failed ({status})")
        weakref.finalize(self, destroy, self._ptr)

    @property
    def supports_batch(self):
        return self._batch is not None

    @property
    def default_batch_size(self):
        return _cuda_batch_width() if self.supports_batch else 1

    def decode_batch(self, features):
        count = len(features)
        if not 1 <= count <= 32 or not self.supports_batch:
            raise ValueError("Invalid RapidFormula-M batch")
        with self._lock:
            cross = []
            for row in features:
                maps = self._cross.run(None, {"features": row.reshape(144, 2048)})
                values = np.stack(maps)
                if values.shape != (12, 16, 144, 32):
                    raise ValueError("Invalid cross-attention output")
                cross.append(np.ascontiguousarray(values, dtype=np.float32))
            pointers = (_FLOAT_PTR * count)(*(x.ctypes.data_as(_FLOAT_PTR) for x in cross))
            ids = np.empty((count, 2561), dtype=np.int32)
            lengths = np.zeros(count, dtype=np.int32)
            status = self._batch(
                self._ptr, pointers, count, count,
                self._tokens.ctypes.data_as(_FLOAT_PTR), self._positions.ctypes.data_as(_FLOAT_PTR),
                self._draft.ctypes.data_as(ct.POINTER(ct.c_int64)),
                ids.ctypes.data_as(ct.POINTER(ct.c_int32)), lengths.ctypes.data_as(ct.POINTER(ct.c_int32)),
            )
            if status or np.any((lengths < 2) | (lengths > 2561)):
                raise RuntimeError(f"RapidFormula-M CUDA batch failed ({status})")
            return [self._table[row[:size]] for row, size in zip(ids, lengths)]

    def __call__(self, features):
        with self._lock:
            maps = self._cross.run(None, {"features": features.reshape(144, 2048)})
            cross = np.ascontiguousarray(np.stack(maps), dtype=np.float32)
            if cross.shape != (12, 16, 144, 32):
                raise ValueError("Invalid cross-attention output")
            cross_ptr = cross.ctypes.data_as(_FLOAT_PTR)
            output = (ct.c_int * 25)()
            history = [0]
            ids = [0] * 5
            for iteration in range(2560):
                offset = len(history) - 1
                pos = self._positions[offset + 2 : offset + 7]
                if len(pos) < 5:
                    pos = np.pad(pos, ((0, 5 - len(pos)), (0, 0)), mode="edge")
                emb = np.ascontiguousarray(self._tokens[ids] + pos, dtype=np.float32)
                if emb.shape != (5, 512):
                    raise ValueError("Invalid decoder embeddings")
                status = self._step(
                    self._ptr, cross_ptr, emb.ctypes.data_as(_FLOAT_PTR), offset, output
                )
                if status:
                    raise RuntimeError(f"RapidFormula-M CUDA replay failed ({status})")
                y = output[:5]
                if not all(0 <= t < len(self._table) for t in y):
                    raise ValueError("Invalid verified token")
                j = 0
                while offset and j < 4 and y[j] != 2 and y[j] == ids[j + 1]:
                    j += 1
                prev_len = len(history)
                history.extend(y[: min(j + 1, 2560 - offset)])
                if _stop(history, iteration, prev_len=prev_len, table=self._table):
                    break
                guess = output[5 + 4 * j : 9 + 4 * j]
                if not all(0 <= t < len(self._draft) for t in guess):
                    raise ValueError("Invalid draft token")
                ids = [y[j], *self._draft[guess]]
            return [self._table[history][None, :]]
