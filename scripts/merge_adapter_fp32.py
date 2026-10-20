"""Stream-merge the v3 LoRA adapter into the base weights in FP32 (no bf16 rounding of the merged result).

W' = W + (alpha / r) * B @ A, computed in fp32 per target tensor; other tensors are copied as stored. Writes shards plus an index
to models/merged-v3-fp32/ (not in git). MTP tensors (mtp.*) are dropped: the official Nimble GGUF has no MTP layer.
Used only for the Phase 1 Ollama-packaging experiment (does rounding explain the gap to the official Q8_0?).
"""
import json
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from nimble_training import REPO_ROOT

paths = json.loads((REPO_ROOT / "models/hf/paths.json").read_text())
out = REPO_ROOT / "models" / "merged-v3-fp32"
out.mkdir(parents=True, exist_ok=True)
base = __import__("pathlib").Path(paths["base"])
adapter_cfg = json.loads((__import__("pathlib").Path(paths["adapter"]) / "adapter_config.json").read_text())
scale = adapter_cfg["lora_alpha"] / adapter_cfg["r"]

lora = {}
with safe_open(paths["adapter"] + "/adapter_model.safetensors", "pt") as f:
    for key in f.keys():
        module, kind = key.removeprefix("base_model.model.").rsplit(".lora_", 1)
        lora.setdefault(module + ".weight", {})[kind[0]] = f.get_tensor(key).float()  # kind = "A.weight" / "B.weight"

index = json.loads((base / "model.safetensors.index.json").read_text())
new_map, merged = {}, 0
for shard in sorted(set(index["weight_map"].values())):
    tensors = {}
    with safe_open(str(base / shard), "pt") as f:
        for name in f.keys():
            if name.startswith("mtp."):
                continue
            tensor = f.get_tensor(name)
            if name in lora:
                ab = lora[name]
                tensor = tensor.float() + scale * (ab["B"] @ ab["A"])
                merged += 1
            tensors[name] = tensor.contiguous()
            new_map[name] = shard
    save_file(tensors, out / shard, metadata={"format": "pt"})
    print(shard, len(tensors), "tensors", flush=True)
assert merged == len(lora), (merged, len(lora))
(out / "model.safetensors.index.json").write_text(json.dumps({"metadata": index.get("metadata", {}), "weight_map": new_map}, indent=1))
for f in base.iterdir():
    if f.suffix != ".safetensors" and f.name != "model.safetensors.index.json":
        shutil.copy(f.resolve(), out / f.name)
print("merged", merged, "tensors, scale", scale)
