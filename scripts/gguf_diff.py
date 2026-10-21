"""Byte-level diff of two GGUF files (run in models/tools/venv-convert): metadata keys that differ, tensors with different bytes.

  gguf_diff.py <a.gguf> <b.gguf>
"""
import hashlib
import sys

import gguf

a, b = gguf.GGUFReader(sys.argv[1], "r"), gguf.GGUFReader(sys.argv[2], "r")


def meta(r):
    out = {}
    for k, f in r.fields.items():
        try:
            v = f.contents()
        except Exception:  # noqa: BLE001
            v = repr(f.parts[-1])
        out[k] = v if len(str(v)) < 300 else hashlib.sha256(str(v).encode()).hexdigest()[:16] + f"(len {len(str(v))})"
    return out


ma, mb = meta(a), meta(b)
for k in sorted(set(ma) | set(mb)):
    if ma.get(k) != mb.get(k):
        print("META", k, "|", ma.get(k), "|", mb.get(k))
ta, tb = {t.name: t for t in a.tensors}, {t.name: t for t in b.tensors}
print("tensors", len(ta), len(tb), "only in a:", sorted(set(ta) - set(tb))[:5], "only in b:", sorted(set(tb) - set(ta))[:5])
diff = [n for n in ta if n in tb and (ta[n].data.tobytes() != tb[n].data.tobytes() or ta[n].tensor_type != tb[n].tensor_type)]
print("tensors with different bytes:", len(diff), diff[:10])
print("order same:", [t.name for t in a.tensors] == [t.name for t in b.tensors])
