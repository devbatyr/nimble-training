"""Quick 4-bit load + README example. Usage: smoke_4bit.py [--skip-linear-attn] [--visual-on-cpu]"""
import argparse
import json
import time

import torch

from nimble_training import REPO_ROOT
from nimble_training.fixtures import readme_example
from nimble_training.quantized_scorer import LINEAR_ATTN_SKIP, QuantizedCandidateScorer

ap = argparse.ArgumentParser()
ap.add_argument("--skip-linear-attn", action="store_true")
ap.add_argument("--visual-on-cpu", action="store_true")
args = ap.parse_args()
paths = json.loads((REPO_ROOT / "models/hf/paths.json").read_text())
t = time.time()
s = QuantizedCandidateScorer(paths["base"], paths["adapter"],
                             skip_modules=LINEAR_ATTN_SKIP if args.skip_linear_attn else None,
                             visual_on_cpu=args.visual_on_cpu)
print("load s", round(time.time() - t, 1), "loading_info", s.loading_info)
print("alloc GiB", torch.cuda.memory_allocated() / 2**30, "reserved", torch.cuda.memory_reserved() / 2**30)
ex = readme_example()
r = s.score(ex["context"], ex["schema"])
print(json.dumps({k: r[k] for k in ("output", "metrics")}, indent=1))
for n, f in r["fields"].items():
    print(n, f["scores"], f["logits"], f["prompt_token_count"])
