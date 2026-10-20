import json

import pytest

from nimble_training import REPO_ROOT


@pytest.fixture(scope="session")
def scorer():
    """One 4-bit scorer for the whole session: two copies do not fit in 12 GB."""
    torch = pytest.importorskip("torch")
    paths_file = REPO_ROOT / "models" / "hf" / "paths.json"
    if not torch.cuda.is_available() or not paths_file.exists():
        pytest.skip("needs the GPU server and downloaded models")
    from nimble_training.quantized_scorer import QuantizedCandidateScorer
    from nimble_training.server.app import load_config

    paths = json.loads(paths_file.read_text())
    return QuantizedCandidateScorer(paths["base"], paths["adapter"], max_input_tokens=load_config()["max_input_tokens"])
