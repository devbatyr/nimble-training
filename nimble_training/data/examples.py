"""Rows -> training examples. Only `context` and the contract question reach the model (see prompts.py)."""
from nimble_training.data.splits import label_of
from nimble_training.errors import PromptTooLong


def build_examples(rows, split, builder, weights, null_policy="exclude", null_weight=0.5, debug=False):
    """Returns (examples, stats). Rows without a label (null under 'exclude') and cards longer than the limit are counted, not used."""
    examples, stats = [], {"rows": len(rows), "examples": 0, "skipped_null": 0, "rejected_too_long": 0, "longest_rejected": None}
    for row in rows:
        label = label_of(row, null_policy)
        if label is None:
            stats["skipped_null"] += 1
            continue
        try:
            prompt = builder.build(row.context)
        except PromptTooLong as exc:
            stats["rejected_too_long"] += 1
            stats["longest_rejected"] = max(stats["longest_rejected"] or 0, exc.tokens)
            continue
        weight = weights["true" if label else "false"] if weights and weights["true"] else 1.0
        if row.reach_1r is None:
            weight *= null_weight
        examples.append({"id": row.id, "split": split, "label": label, "label_index": 1 if label else 0,
                         "candidate_ids": prompt.candidate_ids, "input_ids": prompt.input_ids,
                         "prompt_tokens": prompt.tokens, "weight": weight, "debug": debug})
    stats["examples"] = len(examples)
    return examples, stats
