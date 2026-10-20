"""Random sample of distinct `context` strings from the debug dataset -> data/phase1_contexts.jsonl (not in git).

Only texts are used (latency and A/B comparison); labels are never read.
"""
import argparse
import json
import random

from nimble_training import REPO_ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--source", default=str(REPO_ROOT / "data/incoming/dataset_2026-01-01_2026-10-19_v1.jsonl"))
ap.add_argument("--n", type=int, default=400)
ap.add_argument("--seed", type=int, default=20261020)
ap.add_argument("--out", default=str(REPO_ROOT / "data/phase1_contexts.jsonl"))
args = ap.parse_args()

seen, rows = set(), []
with open(args.source) as f:
    for line in f:
        row = json.loads(line)
        if row["context"] not in seen:
            seen.add(row["context"])
            rows.append({"id": row["id"], "context": row["context"]})
random.Random(args.seed).shuffle(rows)
with open(args.out, "w") as f:
    for row in rows[: args.n]:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"{len(rows)} distinct contexts, wrote {min(args.n, len(rows))} to {args.out}")
