import json
from pathlib import Path

import pytest

from nimble_training import REPO_ROOT
from nimble_training.fixtures import (SIZES, SYNTHETIC_HEADER, card_example, readme_example,
                                      synthetic_path, tp_hit_schema)
from nimble.scoring.parallel_schema import validate_schema


def test_card_example_is_contract_text():
    card = card_example()
    assert card.startswith("SETUP\nSymbol: SOLUSDT")
    assert "MARKET SENTIMENT" in card


def test_readme_example_is_valid_schema():
    example = readme_example()
    validate_schema(example["schema"])
    assert example["context"]


def test_tp_hit_schema_is_valid():
    validate_schema(tp_hit_schema())


def test_synthetic_cards_are_marked():
    for size in SIZES:
        assert synthetic_path(size).read_text().startswith(SYNTHETIC_HEADER)


@pytest.mark.models
@pytest.mark.parametrize("size", SIZES)
def test_synthetic_token_count(size):
    paths_file = REPO_ROOT / "models" / "hf" / "paths.json"
    if not paths_file.exists():
        pytest.skip("models not downloaded")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(json.loads(paths_file.read_text())["base"])
    count = len(tokenizer.encode(synthetic_path(size).read_text(), add_special_tokens=False))
    assert abs(count - size) <= 0.05 * size
