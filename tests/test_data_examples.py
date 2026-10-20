"""Prompt/example tests: need the Qwen tokenizer + adapter schema_config (models/hf on the server, models/tokenizer on voyager)."""
import json

import pytest

from nimble_training.data.examples import build_examples
from nimble_training.data.validate import load_and_validate
from nimble_training.errors import PromptTooLong
from nimble_training.fixtures import FIXTURES, card_example
from nimble_training.noul import REACH_1R_INSTRUCTIONS, questions_to_schema, reach_1r_question
from tests.rowfactory import make_row, write_jsonl

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def builder():
    from nimble_training.data.prompts import PromptBuilder, locate

    try:
        locate()
    except FileNotFoundError:
        pytest.skip("tokenizer not available")
    return PromptBuilder()


def rows_of(tmp_path, makes):
    rows, report = load_and_validate(write_jsonl(tmp_path / "e.jsonl", makes))
    assert not report.errors, report.errors
    return rows


def test_no_label_or_decision_value_reaches_the_prompt(tmp_path, builder):
    make = make_row(1, kind="true_tp", id="replay:LEAKID-4f2a:1")
    make["labels"].update({"r_multiple": 13579.2468, "fees_r": 24680.1357, "net_r": 13579.2468 - 24680.1357, "mfe_r": 97531.8642,
                           "mae_r": -86420.9753, "bars_to_outcome": 424242})
    make["decision"] = {"source": "LEAKSRC-91ab", "confidence": 98765.4321, "approved": True, "reason": "LEAKREASON-77cd"}
    [row] = rows_of(tmp_path, [make])
    [example], _ = build_examples([row], "train", builder, None)
    text = builder.tokenizer.decode(example["input_ids"])
    for marker in ("13579", "24680", "97531", "86420", "424242", "LEAKSRC", "98765", "LEAKREASON", "LEAKID", "sl_hit", "tp_hit", "outcome", "net_r",
                   "r_multiple", "mfe", "decision", "confidence", "SOLUSDT:2026"):
        assert marker not in text, marker
    assert card_example().split("\n")[1] in text            # the card goes in as is
    assert REACH_1R_INSTRUCTIONS in text                     # plus the contract question
    assert "labels" not in text


def test_prompt_is_identical_to_the_servers(tmp_path, builder):
    """Server path: request questions -> questions_to_schema -> the adapter's prompt builder (limit 4096)."""
    from nimble_training.data.prompts import locate

    _, adapter = locate()
    from nimble_training.contract import validate_contract

    request = {"model": "trading-nimble:v0", "state": card_example(), "questions": reach_1r_question()}
    schema, problem = questions_to_schema(request["questions"])
    assert problem is None
    prepare = validate_contract(json.loads((adapter / "schema_config.json").read_text()), builder.tokenizer)
    served = prepare(builder.tokenizer, request["state"], schema, 4096)
    ours = builder.build(card_example())
    assert ours.input_ids == served.full_ids[0] and ours.candidate_ids == served.candidate_ids[0]
    assert ours.tokens == 754  # same as usage.input_tokens of the Phase 1 server for the contract card


def test_label_index_and_weights(tmp_path, builder):
    rows = rows_of(tmp_path, [make_row(1, kind="true_tp"), make_row(2, kind="false"), make_row(3, kind="null"), make_row(4, kind="true_neutral")])
    weights = {"true": 2.0, "false": 0.5}
    examples, stats = build_examples(rows, "train", builder, weights)
    assert [e["label"] for e in examples] == [True, False, True] and [e["label_index"] for e in examples] == [1, 0, 1]
    assert [e["weight"] for e in examples] == [2.0, 0.5, 2.0]
    assert stats["skipped_null"] == 1 and stats["examples"] == 3                      # null in train: no example
    assert all(e["candidate_ids"] == examples[0]["candidate_ids"] and len(e["candidate_ids"]) == 2 for e in examples)
    false_id, true_id = examples[0]["candidate_ids"]
    assert builder.tokenizer.decode([false_id]) == "A" and builder.tokenizer.decode([true_id]) == "B"
    as_false, _ = build_examples(rows, "train", builder, weights, null_policy="as_false", null_weight=0.5)
    assert len(as_false) == 4 and as_false[2]["label"] is False and as_false[2]["weight"] == 0.25


def test_card_over_the_limit_is_rejected_not_truncated(tmp_path, builder):
    long_card = (FIXTURES / "card_v1_synthetic_2048tok.txt").read_text()
    with pytest.raises(PromptTooLong, match="limit is 2048"):
        builder.build(long_card)
    assert builder.length(long_card) > 2048
    [row] = rows_of(tmp_path, [make_row(1)])
    row.context = long_card
    examples, stats = build_examples([row], "train", builder, None)
    assert examples == [] and stats["rejected_too_long"] == 1 and stats["longest_rejected"] > 2048
    assert builder.build(card_example()).tokens < 2048
