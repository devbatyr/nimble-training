"""Read-only dump of GGUF metadata and tensor summary. Run: uv run --no-project --with gguf python scripts/inspect_gguf.py <file.gguf>"""
import collections
import sys

from gguf import GGUFReader

reader = GGUFReader(sys.argv[1])
for key, field in reader.fields.items():
    value = field.contents() if hasattr(field, "contents") else None
    text = repr(value)
    print(f"{key} = {text[:160]}{'...' if len(text) > 160 else ''}")
kinds = collections.Counter(t.tensor_type.name for t in reader.tensors)
print("tensors:", len(reader.tensors), dict(kinds))
print("names (first 6):", [t.name for t in reader.tensors[:6]])
print("non-layer names:", sorted({t.name for t in reader.tensors if not t.name.startswith("blk.")}))
