"""Merge a LoRA adapter into the base on CPU exactly as Nimble's README does (bf16, `merge_and_unload(safe_merge=True)`).

  merge_adapter_bf16.py <adapter_dir> <out_dir>

Same procedure that produced models/merged-v3-bf16 in Phase 0/1 (scripts/phase0_bf16_reference.py), now for any adapter. Output: model.safetensors,
config and tokenizer files in <out_dir>. The fp32 variant (scripts/merge_adapter_fp32.py) was measured in Phase 1 to be further from the official
Q8_0 (0.49 % RMS vs 0.13 %), so bf16 is the release default.
"""
import json
import sys
import time
from pathlib import Path

import torch

from nimble_training import REPO_ROOT


def main(adapter, out):
    from peft import PeftModel
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    paths = json.loads((REPO_ROOT / "models" / "hf" / "paths.json").read_text())
    started = time.time()
    base = Qwen3_5ForConditionalGeneration.from_pretrained(paths["base"], dtype=torch.bfloat16, device_map="cpu")
    merged = PeftModel.from_pretrained(base, adapter).merge_and_unload(safe_merge=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out)
    AutoTokenizer.from_pretrained(paths["base"]).save_pretrained(out)
    print("merge seconds", round(time.time() - started, 1), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
