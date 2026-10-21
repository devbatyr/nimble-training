"""Proxy tests on a mock Ollama (httpx MockTransport): no GPU, no model."""
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from nimble_training.fixtures import REACH_1R_INSTRUCTIONS, card_example
from nimble_training.proxy import app as proxy_app
from nimble_training.proxy.app import create_app, load_config
from nimble_training.server import calibration as calibration_mod

QUESTION = {"reach_1r": {"type": "noul", "instructions": REACH_1R_INSTRUCTIONS}}


class MockOllama:
    def __init__(self, status=200, models=("trading-nimble-exp:v3-q8",), p=0.61, exc=None):
        self.status, self.models, self.p, self.exc = status, models, p, exc
        self.calls = []

    def __call__(self, request: httpx.Request):
        if self.exc:
            raise self.exc
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": m} for m in self.models]})
        body = json.loads(request.content)
        self.calls.append(body)
        if self.status != 200:
            return httpx.Response(self.status, text="boom")
        return httpx.Response(200, json={"model": body["model"], "answers": {"reach_1r": {"type": "noul", "noul": self.p}}, "usage": {"input_tokens": 654}})


def make(mock):
    config = load_config()
    client = httpx.AsyncClient(base_url=config["ollama_url"], transport=httpx.MockTransport(mock))
    return config, create_app(config, client=client)


def body(**over):
    return {"model": "trading-nimble-exp:v3-proxy", "state": card_example(), "questions": QUESTION, **over}


def test_forwards_and_adds_model_version_without_touching_p():
    mock = MockOllama(p=0.6123456789)
    config, app = make(mock)
    with TestClient(app) as c:
        r = c.post("/v1/systemone", json=body())
    assert r.status_code == 200
    data = r.json()
    assert data["answers"]["reach_1r"] == {"type": "noul", "noul": 0.6123456789} and data["usage"] == {"input_tokens": 654}
    assert data["model"] == config["model_name"] and data["model_version"] == app.state.model_version
    assert mock.calls[0]["model"] == config["ollama_model"] and mock.calls[0]["state"] == card_example() and mock.calls[0]["questions"] == QUESTION


def test_model_version_rule_and_calibration_endpoint():
    _, app = make(MockOllama())
    cal = calibration_mod.load(load_config()["calibration_path"])
    assert app.state.model_version == calibration_mod.model_version("v3exp", cal["adapter_revision"], cal)
    with TestClient(app) as c:
        got = c.get("/v1/models/trading-nimble-exp:v3-proxy/calibration")
        assert got.status_code == 200 and got.json()["temperature"] == 1.0
        assert c.get("/v1/models/other/calibration").status_code == 404


@pytest.mark.parametrize("override,status", [({"model": "nope"}, 404), ({"state": "  "}, 400), ({"questions": {}}, 400),
                                             ({"questions": {"x": {"type": "choice", "instructions": "i"}}}, 400),
                                             ({"state": "x" * 70000}, 400)])
def test_request_errors_do_not_reach_ollama(override, status):
    mock = MockOllama()
    _, app = make(mock)
    with TestClient(app) as c:
        assert c.post("/v1/systemone", json=body(**override)).status_code == status
        assert c.post("/v1/systemone", content=b"not json").status_code == 400
    assert mock.calls == []


@pytest.mark.parametrize("mock,status", [(MockOllama(status=413), 413), (MockOllama(status=400), 400), (MockOllama(status=500), 503),
                                         (MockOllama(status=404), 503), (MockOllama(exc=httpx.ConnectError("down")), 503),
                                         (MockOllama(exc=httpx.ReadTimeout("slow")), 503)])
def test_upstream_failures_map_to_contract_errors(mock, status):
    _, app = make(mock)
    with TestClient(app) as c:
        assert c.post("/v1/systemone", json=body()).status_code == status


def test_health_checks_ollama_and_model():
    _, app = make(MockOllama())
    with TestClient(app) as c:
        assert c.get("/health").json()["model_version"] == app.state.model_version
    _, app = make(MockOllama(models=("something-else",)))
    with TestClient(app) as c:
        r = c.get("/health")
        assert r.status_code == 503 and r.json()["status"] == "model_missing"
    _, app = make(MockOllama(exc=httpx.ConnectError("down")))
    with TestClient(app) as c:
        assert c.get("/health").status_code == 503


def test_disconnected_client_does_not_reach_ollama(monkeypatch):
    async def gone(request):
        return True

    monkeypatch.setattr(proxy_app, "client_gone", gone)
    mock = MockOllama()
    _, app = make(mock)
    with TestClient(app) as c:
        assert c.post("/v1/systemone", json=body()).status_code == 499
    assert mock.calls == [] and app.state.proxy["dropped"] == 1


def test_calibration_must_match_version_and_name(tmp_path):
    config = load_config()
    bad = json.loads(open(config["calibration_path"]).read())
    bad["temperature"] = 1.5                      # content changes -> stored model_version no longer matches
    (tmp_path / "c.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="model_version"):
        create_app({**config, "calibration_path": str(tmp_path / "c.json")})
    wrong = dict(config, model_name="other")
    with pytest.raises(ValueError, match="does not match"):
        create_app(wrong)
