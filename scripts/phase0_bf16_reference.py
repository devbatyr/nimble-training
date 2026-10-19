"""Optional bf16 reference: merge the v3 adapter on CPU (as in Nimble's README), then score the two Phase 0 inputs
with the stock CudaCandidateScorer, weights above a 10 GiB GPU budget streamed from host RAM.

schema_config.json is deliberately not copied into the merged folder: Nimble's validate_contract rejects v3's saved
contract (see nimble_training/contract.py), and without the file the scorer falls back to the same legacy prompt
builder that validate_contract would return for this schema width.
"""
import json
import time

import torch

from nimble_training import REPO_ROOT
from nimble_training.fixtures import card_example, readme_example, tp_hit_schema

MERGED = REPO_ROOT / "models" / "merged-v3-bf16"


def merge(paths, cfg):
    from peft import PeftModel
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    started = time.time()
    base = Qwen3_5ForConditionalGeneration.from_pretrained(paths["base"], dtype=torch.bfloat16, device_map="cpu")
    merged = PeftModel.from_pretrained(base, paths["adapter"]).merge_and_unload(safe_merge=True)
    merged.save_pretrained(MERGED)
    AutoTokenizer.from_pretrained(paths["base"]).save_pretrained(MERGED)
    print("merge seconds", time.time() - started, flush=True)


def main():
    import yaml

    paths = json.loads((REPO_ROOT / "models/hf/paths.json").read_text())
    cfg = yaml.safe_load((REPO_ROOT / "configs/models.yaml").read_text())
    if not (MERGED / "config.json").exists():
        merge(paths, cfg)
    from nimble.scoring.cuda_scorer import CudaCandidateScorer

    started = time.time()
    scorer = CudaCandidateScorer(model_path=str(MERGED), model_id=cfg["adapter"]["repo"],
                                 revision=cfg["adapter"]["revision"], max_input_tokens=8192,
                                 device_map="auto", max_gpu_memory="10GiB")
    print("load seconds", time.time() - started, scorer.runtime, flush=True)
    readme = readme_example()
    out = {"runtime": scorer.runtime, "temperature": scorer.temperature, "cases": {}}
    for name, context, schema in [("readme", readme["context"], readme["schema"]),
                                  ("card_contract_tp_hit", card_example(), tp_hit_schema())]:
        scorer.score(context, schema)  # warm-up
        result = scorer.score(context, schema)
        out["cases"][name] = {"output": result["output"], "metrics": result["metrics"],
                              "probabilities": {f: v["scores"] for f, v in result["fields"].items()},
                              "logits": {f: v["logits"] for f, v in result["fields"].items()},
                              "prompt_tokens": {f: v["prompt_token_count"] for f, v in result["fields"].items()}}
        print(name, json.dumps(out["cases"][name]["probabilities"]), flush=True)
    path = REPO_ROOT / "reports" / "phase0" / "bf16_reference.json"
    path.write_text(json.dumps(out, indent=2))
    print("written", path)


if __name__ == "__main__":
    main()
