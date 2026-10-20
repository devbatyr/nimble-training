"""Compare dequantized tensors of two GGUF files (run in models/tools/venv-convert): relative RMS difference per tensor.

  gguf_compare_tensors.py <official.gguf> <ours.gguf> [name ...]
"""
import sys

import gguf
import numpy as np
from gguf import quants

a, b = gguf.GGUFReader(sys.argv[1], "r"), gguf.GGUFReader(sys.argv[2], "r")
ta, tb = {t.name: t for t in a.tensors}, {t.name: t for t in b.tensors}
names = sys.argv[3:] or ["token_embd.weight", "output.weight", "blk.0.ffn_gate.weight", "blk.3.attn_q.weight", "blk.10.ffn_down.weight",
                         "blk.0.ssm_out.weight", "blk.0.attn_qkv.weight"]


def dequant(t):
    return quants.dequantize(t.data, t.tensor_type).astype(np.float32) if t.tensor_type.name != "F32" else np.asarray(t.data, dtype=np.float32)


rels = []
for name in names:
    if name not in ta or name not in tb:
        print(name, "missing in", "official" if name not in ta else "ours")
        continue
    x, y = dequant(ta[name]), dequant(tb[name])
    if x.shape != y.shape:
        print(name, "shape differs", x.shape, y.shape); continue
    rel = float(np.sqrt(np.mean((x - y) ** 2)) / np.sqrt(np.mean(x ** 2)))
    rels.append(rel)
    print(f"{name:32s} {ta[name].tensor_type.name:5s} rel RMS diff {rel:.5f}  identical {np.array_equal(x, y)}")
