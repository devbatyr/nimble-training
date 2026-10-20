"""Warm-up: run cards of several lengths so Triton kernels are compiled before the first real request.

Real replay cards are ~450 tokens (prompt ~650); the contract example is ~590 and synthetic cards are longer, so
shorter warm-up cards are made by dropping trailing lines of the contract example. Warm-up texts are not data.
"""
import logging

from nimble_training.fixtures import card_example, reach_1r_schema, synthetic_card

log = logging.getLogger("trading_nimble")


def warmup_card(tokenizer, target: int) -> str:
    lines = card_example().rstrip("\n").split("\n")
    text = "\n".join(lines)
    if len(tokenizer.encode(text, add_special_tokens=False)) <= target:
        return synthetic_card(tokenizer, target)
    while len(lines) > 5 and len(tokenizer.encode("\n".join(lines), add_special_tokens=False)) > target:
        lines.pop()
    return "\n".join(lines)


def warmup(scorer, config):
    for length in config["warmup_lengths"]:
        result = scorer.score(warmup_card(scorer.tokenizer, length), reach_1r_schema())
        log.info("warm-up card ~%d tokens -> %d prompt tokens in %.2fs", length,
                 result["fields"]["reach_1r"]["prompt_token_count"], result["metrics"]["total_seconds"])
