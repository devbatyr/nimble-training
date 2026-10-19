"""Phase 0 measurements for the 4-bit scorer. Run on the GPU server; writes reports/phase0/probe_<variant>.json.

Usage: phase0_probe.py [--variant default|visual_cpu|skip_linear_attn] [--skip-long]
"""
import argparse
import json
import os
import resource
import statistics
import subprocess
import time
from datetime import datetime, timezone

import torch

from nimble_training import REPO_ROOT
from nimble_training.fixtures import (SIZES, card_example, readme_example, synthetic_path, tp_hit_schema)
from nimble_training.quantized_scorer import LINEAR_ATTN_SKIP, QuantizedCandidateScorer

REPEATS = 5


def nvidia_smi_process_mib():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        pid, mib = [x.strip() for x in line.split(",")]
        if int(pid) == os.getpid():
            return int(mib)
    return None


def nvidia_smi_total_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    used, total = [int(x) for x in out.split(",")]
    return used, total


def rss_mib():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) / 1024


def measure(scorer, name, context, schema):
    first = scorer.score(context, schema)  # warm-up (Triton/fla kernels compile per shape)
    runs = [scorer.score(context, schema) for _ in range(REPEATS)]
    times = [r["metrics"]["total_seconds"] for r in runs]
    probs = {f: [r["fields"][f]["scores"] for r in runs] for f in first["fields"]}
    logits = {f: [r["fields"][f]["logits"] for r in runs] for f in first["fields"]}
    identical = all(p == probs[f][0] for f in probs for p in probs[f]) and \
        all(l == logits[f][0] for f in logits for l in logits[f])
    max_diff = max(abs(p[k] - probs[f][0][k]) for f in probs for p in probs[f] for k in p)
    return {
        "name": name,
        "prompt_tokens": {f: v["prompt_token_count"] for f, v in first["fields"].items()},
        "seconds_median": statistics.median(times), "seconds_max": max(times), "seconds_all": times,
        "warmup_seconds": first["metrics"]["total_seconds"],
        "peak_alloc_gib": max(r["metrics"]["cuda_peak_active_gib"] for r in runs),
        "output": first["output"],
        "probabilities": {f: first["fields"][f]["scores"] for f in first["fields"]},
        "logits": {f: first["fields"][f]["logits"] for f in first["fields"]},
        "deterministic_bitwise": identical, "max_prob_diff_across_repeats": max_diff,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="default", choices=["default", "visual_cpu", "skip_linear_attn"])
    ap.add_argument("--skip-long", action="store_true")
    args = ap.parse_args()
    paths = json.loads((REPO_ROOT / "models/hf/paths.json").read_text())
    used0, total = nvidia_smi_total_mib()
    started = time.time()
    scorer = QuantizedCandidateScorer(
        paths["base"], paths["adapter"],
        skip_modules=LINEAR_ATTN_SKIP if args.variant == "skip_linear_attn" else None,
        visual_on_cpu=args.variant == "visual_cpu")
    load_seconds = time.time() - started
    import bitsandbytes as bnb
    n4 = sum(isinstance(m, bnb.nn.Linear4bit) for m in scorer.model.modules())
    torch.cuda.synchronize()
    result = {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "variant": args.variant,
        "versions": {"torch": torch.__version__, "bitsandbytes": bnb.__version__},
        "load": {"seconds": load_seconds, "host_rss_mib": rss_mib(),
                 "host_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                 "cuda_allocated_gib": torch.cuda.memory_allocated() / 2**30,
                 "cuda_reserved_gib": torch.cuda.memory_reserved() / 2**30,
                 "nvidia_smi_process_mib": nvidia_smi_process_mib(),
                 "gpu_used_mib_before_load": used0, "gpu_total_mib": total,
                 "linear4bit_modules": n4, "loading_info": scorer.loading_info},
        "cases": [],
    }
    readme = readme_example()
    cases = [("readme", readme["context"], readme["schema"]),
             ("card_contract_tp_hit", card_example(), tp_hit_schema())]
    for size in SIZES[: 1 if args.skip_long else None]:
        cases.append((f"synthetic_{size}", synthetic_path(size).read_text(), tp_hit_schema()))
    for name, context, schema in cases:
        torch.cuda.empty_cache()
        try:
            result["cases"].append(measure(scorer, name, context, schema))
        except Exception as exc:  # record failures (e.g. OOM) instead of losing the run
            result["cases"].append({"name": name, "error": repr(exc)})
            torch.cuda.empty_cache()
        result["after_cases_nvidia_smi_process_mib"] = nvidia_smi_process_mib()
        print(json.dumps(result["cases"][-1])[:300], flush=True)
    out = REPO_ROOT / "reports" / "phase0" / f"probe_{args.variant}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print("written", out)


if __name__ == "__main__":
    main()
