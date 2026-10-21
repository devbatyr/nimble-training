"""Server tests with a fake scorer (no GPU)."""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from nimble_training import REPO_ROOT
from nimble_training.errors import PromptTooLong
from nimble_training.fixtures import REACH_1R_INSTRUCTIONS, card_example
from nimble_training.server import calibration as calibration_mod
from nimble_training.server.app import create_app, load_config

NAME = "trading-nimble:v0"
QUESTION = {"reach_1r": {"type": "noul", "instructions": REACH_1R_INSTRUCTIONS}}


class FakeScorer:
    def __init__(self, delay=0.0, token_limit=None):
        self.delay, self.token_limit = delay, token_limit
        self.active = self.max_active = 0
        self.guard = threading.Lock()

    def score(self, context, schema):
        with self.guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(self.delay)
            tokens = len(context.split())
            if self.token_limit and tokens > self.token_limit:
                raise PromptTooLong(tokens, self.token_limit)
            p = 0.25 + (len(context) % 50) / 100  # deterministic function of the text
            return {"fields": {name: {"scores": {"true": p, "false": 1 - p}, "prompt_token_count": tokens}
                               for name in schema}, "metrics": {"total_seconds": self.delay}}
        finally:
            with self.guard:
                self.active -= 1


def make_config(tmp_path, **overrides):
    config = load_config()
    calibration = json.loads((REPO_ROOT / config["calibration_path"]).read_text())
    calibration.update(overrides.pop("calibration", {}))
    calibration["model_version"] = calibration_mod.model_version(config["version_prefix"], calibration["adapter_revision"], calibration)
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(calibration))
    return {**config, "calibration_path": str(path), **overrides}


@pytest.fixture
def client(tmp_path):
    scorer = FakeScorer()
    with TestClient(create_app(make_config(tmp_path), scorer=scorer)) as c:
        c.scorer = scorer
        yield c


def post(client, **body):
    return client.post("/v1/systemone", json={"model": NAME, "state": card_example(), "questions": QUESTION, **body})


def test_response_shape_matches_contract(client):
    response = post(client)
    assert response.status_code == 200
    body = response.json()
    assert set(body) <= {"model", "model_version", "answers", "usage"}
    assert body["model"] == NAME and body["model_version"].startswith("v0-nimble3-8e927b9-cal")
    assert set(body["answers"]) == {"reach_1r"}
    answer = body["answers"]["reach_1r"]
    assert set(answer) == {"type", "noul"} and answer["type"] == "noul"  # no `answer`, no `probabilities`
    assert isinstance(answer["noul"], float) and 0.0 <= answer["noul"] <= 1.0


def test_bot_parsing_rules_on_contract_example(client):
    """What trading-bot does with the answer (contract section 2): answers.<name>.noul in [0, 1]."""
    body = post(client).json()
    noul = body["answers"]["reach_1r"]["noul"]
    assert 0 <= noul <= 1
    assert isinstance(body["model_version"], str) and body["model"] == NAME


def test_unknown_model_404(client):
    assert post(client, model="trading-nimble:v9").status_code == 404
    assert client.get("/v1/models/other/calibration").status_code == 404


@pytest.mark.parametrize("body", [
    {"state": ""}, {"state": "   "}, {"state": None}, {"questions": {}}, {"questions": None},
    {"questions": {"q": {"type": "choice", "instructions": "x", "criteria": {"a": "b"}}}},
    {"questions": {"q": {"type": "score", "instructions": "x"}}},
    {"questions": {"q": {"type": "noul", "instructions": ""}}},
    {"questions": {"q": {"type": "noul"}}},
])
def test_bad_input_400(client, body):
    assert post(client, **body).status_code == 400


def test_non_json_400(client):
    assert client.post("/v1/systemone", content=b"not json").status_code == 400


def test_text_over_64kib_400(client):
    assert post(client, state="x " * 40000).status_code == 400


def test_prompt_over_scorer_limit_413(tmp_path):
    with TestClient(create_app(make_config(tmp_path), scorer=FakeScorer(token_limit=10))) as c:
        response = post(c)
        assert response.status_code == 413
        assert "tokens" in response.json()["error"]


def test_calibration_endpoint_serves_file(client):
    body = client.get(f"/v1/models/{NAME}/calibration").json()
    assert body["temperature"] == 1.0 and body["trained_on_schema"] == "card_v1" and body["calibrated"] is False
    assert body["reliability"] == [] and body["metrics"] is None
    assert body["model_version"] == client.app.state.model_version


def test_model_version_stable_and_tracks_calibration(tmp_path):
    a = make_config(tmp_path)
    v1 = create_app(a, scorer=FakeScorer()).state.model_version
    assert create_app(a, scorer=FakeScorer()).state.model_version == v1
    b = make_config(tmp_path, calibration={"temperature": 1.5})
    assert create_app(b, scorer=FakeScorer()).state.model_version != v1


def test_stale_model_version_in_file_is_rejected(tmp_path):
    config = make_config(tmp_path)
    data = json.loads(open(config["calibration_path"]).read())
    data["temperature"] = 2.0  # file edited without refreshing model_version
    open(config["calibration_path"], "w").write(json.dumps(data))
    with pytest.raises(ValueError, match="expected"):
        create_app(config, scorer=FakeScorer())


def test_repo_calibration_file_is_consistent():
    """The committed calibration/trading-nimble-v0.json carries the version the server will compute."""
    config = load_config()
    create_app(config, scorer=FakeScorer())  # raises on mismatch


def test_requests_are_serialized(tmp_path):
    scorer = FakeScorer(delay=0.05)
    with TestClient(create_app(make_config(tmp_path), scorer=scorer)) as c:
        with ThreadPoolExecutor(8) as pool:
            statuses = list(pool.map(lambda i: post(c, state=f"card {i}").status_code, range(8)))
    assert statuses == [200] * 8
    assert scorer.max_active == 1


def test_health_503_until_loaded(tmp_path):
    release = threading.Event()

    def factory(config):
        release.wait(10)
        return FakeScorer()

    warmed = []
    app = create_app(make_config(tmp_path), scorer_factory=factory, warmup=lambda s, c: warmed.append(1))
    with TestClient(app) as c:
        assert c.get("/health").status_code == 503
        assert post(c).status_code == 503
        release.set()
        deadline = time.time() + 5
        while c.get("/health").status_code != 200 and time.time() < deadline:
            time.sleep(0.05)
        assert c.get("/health").status_code == 200 and warmed == [1]


def test_failed_model_load_calls_the_exit_hook_and_health_reports_failed(tmp_path):
    seen = []

    def broken_factory(config):
        raise RuntimeError("CUDA out of memory")

    app = create_app(make_config(tmp_path), scorer_factory=broken_factory, on_startup_failure=seen.append)
    with TestClient(app) as c:
        deadline = time.time() + 5
        while not seen and time.time() < deadline:
            time.sleep(0.02)
        assert len(seen) == 1 and "out of memory" in str(seen[0])
        response = c.get("/health")
        assert response.status_code == 503 and response.json()["status"] == "failed"


def test_server_main_exits_non_zero_on_failed_load():
    import subprocess
    import sys
    code = ("import os; os._exit = lambda c: (_ for _ in ()).throw(SystemExit(c)); "
            "from nimble_training.server.__main__ import exit_on_startup_failure as f; f(RuntimeError('oom'))")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT)
    assert proc.returncode == 3 and "model did not load" in proc.stderr
