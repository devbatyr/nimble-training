"""Warm-up: run cards of several lengths so Triton kernels are compiled before the first real request."""
import logging

from nimble_training.fixtures import reach_1r_schema, synthetic_card

log = logging.getLogger("trading_nimble")


def warmup(scorer, config):
    for length in config["warmup_lengths"]:
        context = synthetic_card(scorer.tokenizer, length)
        result = scorer.score(context, reach_1r_schema())
        log.info("warm-up card ~%d tokens -> %d prompt tokens in %.2fs", length,
                 result["fields"]["reach_1r"]["prompt_token_count"], result["metrics"]["total_seconds"])
