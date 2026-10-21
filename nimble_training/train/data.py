"""Training examples from the Phase 2 pipeline (`examples-{train,valid}.jsonl`): tokens only, no labels/decision access."""
import hashlib
import json
import random
from pathlib import Path

REQUIRED = ("id", "input_ids", "candidate_ids", "label_index", "weight")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_examples(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            missing = [k for k in REQUIRED if k not in row]
            if missing:
                raise ValueError(f"{path}: example {row.get('id')} lacks {missing}")
            rows.append(row)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{path}: duplicate ids")
    return rows


def select(rows, n, seed, include_longest=False):
    """Deterministic subset: a seeded random sample of n examples, returned in file order. n=None/0 -> all.

    include_longest: the longest example (first one on ties) is always in the sample; if the draw missed it, it takes
    the place of the last drawn row.
    """
    if not n or n >= len(rows):
        return list(rows)
    chosen = sorted(random.Random(seed).sample(range(len(rows)), n))
    if include_longest:
        longest = max(range(len(rows)), key=lambda i: (len(rows[i]["input_ids"]), -i))
        if longest not in chosen:
            chosen = sorted(chosen[:-1] + [longest])
    return [rows[i] for i in chosen]


def to_batch_row(example):
    """Row in the shape of Nimble's `CandidateCollator` (`labels` = index of the gold candidate) plus the sample weight."""
    return {"id": example["id"], "input_ids": example["input_ids"], "candidate_ids": example["candidate_ids"],
            "labels": example["label_index"], "weight": float(example["weight"])}


def collate(collator, rows):
    """Nimble's collator plus per-example weights (`weights` tensor)."""
    import torch

    batch = collator([{k: v for k, v in r.items() if k != "weight"} for r in rows])
    batch["weights"] = torch.tensor([r["weight"] for r in rows], dtype=torch.float32)
    return batch
