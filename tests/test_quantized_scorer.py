import json
import math

import pytest

from nimble_training import REPO_ROOT
from nimble_training.fixtures import readme_example

pytestmark = [pytest.mark.gpu, pytest.mark.models]


def test_readme_example_in_4bit():
    torch = pytest.importorskip("torch")
    paths_file = REPO_ROOT / "models" / "hf" / "paths.json"
    if not torch.cuda.is_available() or not paths_file.exists():
        pytest.skip("needs the GPU server and downloaded models")
    from nimble_training.quantized_scorer import QuantizedCandidateScorer

    paths = json.loads(paths_file.read_text())
    scorer = QuantizedCandidateScorer(paths["base"], paths["adapter"])
    example = readme_example()
    result = scorer.score(example["context"], example["schema"])
    assert result["output"] == {"priority": "HIGH", "requires_review": True}
    for field in result["fields"].values():
        assert all(math.isfinite(v) for v in field["logits"].values())
        assert abs(sum(field["scores"].values()) - 1.0) < 1e-5
