"""Where do the 4-bit scorer's VRAM bytes go? Prints bytes per top-level component."""
import json
from collections import defaultdict

import torch

from nimble_training import REPO_ROOT
from nimble_training.quantized_scorer import QuantizedCandidateScorer

paths = json.loads((REPO_ROOT / "models/hf/paths.json").read_text())
s = QuantizedCandidateScorer(paths["base"], paths["adapter"])
agg = defaultdict(lambda: [0, 0])
seen = set()
for name, t in list(s.model.named_parameters()) + list(s.model.named_buffers()):
    if id(t) in seen or t.device.type != "cuda":
        continue
    seen.add(id(t))
    key = ("lora" if "lora_" in name else "visual" if ".visual." in name else "embed_tokens" if "embed_tokens" in name
           else "lm_head" if "lm_head" in name else "language_model.layers" if ".layers." in name else name.split(".")[-2])
    agg[key][0] += t.numel() * t.element_size()
    agg[key][1] += t.numel()
for k, (b, n) in sorted(agg.items(), key=lambda kv: -kv[1][0]):
    print(f"{k:28s} {b / 2**30:6.2f} GiB  {n / 1e6:9.1f}M elems")
print("total", sum(b for b, _ in agg.values()) / 2**30, "allocated", torch.cuda.memory_allocated() / 2**30)
