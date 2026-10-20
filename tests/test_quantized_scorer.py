import math

import pytest

from nimble_training.fixtures import readme_example

pytestmark = [pytest.mark.gpu, pytest.mark.models]


def test_readme_example_in_4bit(scorer):
    example = readme_example()
    result = scorer.score(example["context"], example["schema"])
    assert result["output"] == {"priority": "HIGH", "requires_review": True}
    for field in result["fields"].values():
        assert all(math.isfinite(v) for v in field["logits"].values())
        assert abs(sum(field["scores"].values()) - 1.0) < 1e-5
