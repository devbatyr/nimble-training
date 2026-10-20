"""Server + real 4-bit scorer on the GPU server."""
import json

import pytest
from fastapi.testclient import TestClient

from nimble_training import REPO_ROOT
from nimble_training.fixtures import REACH_1R_INSTRUCTIONS, card_example, reach_1r_schema
from nimble_training.server.app import create_app, load_config

pytestmark = [pytest.mark.gpu, pytest.mark.models]
NAME = "trading-nimble:v0"


@pytest.fixture(scope="module")
def scorer():
    torch = pytest.importorskip("torch")
    paths_file = REPO_ROOT / "models" / "hf" / "paths.json"
    if not torch.cuda.is_available() or not paths_file.exists():
        pytest.skip("needs the GPU server and downloaded models")
    from nimble_training.quantized_scorer import QuantizedCandidateScorer

    paths = json.loads(paths_file.read_text())
    return QuantizedCandidateScorer(paths["base"], paths["adapter"], max_input_tokens=load_config()["max_input_tokens"])


def test_contract_card_reach_1r_deterministic_and_equals_direct_call(scorer):
    body = {"model": NAME, "state": card_example(),
            "questions": {"reach_1r": {"type": "noul", "instructions": REACH_1R_INSTRUCTIONS}}}
    with TestClient(create_app(load_config(), scorer=scorer)) as client:
        answers = []
        for _ in range(10):
            response = client.post("/v1/systemone", json=body)
            assert response.status_code == 200
            data = response.json()
            assert set(data["answers"]["reach_1r"]) == {"type", "noul"}
            answers.append(data["answers"]["reach_1r"]["noul"])
    assert 0.0 <= answers[0] <= 1.0
    assert len(set(answers)) == 1  # bitwise identical across 10 repeats
    direct = scorer.score(card_example(), reach_1r_schema())["fields"]["reach_1r"]["scores"]["true"]
    assert answers[0] == direct
