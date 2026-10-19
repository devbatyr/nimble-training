"""Query Ollama nimble-v3:9b (Q8_0) /v1/systemone on the Phase 0 inputs; save raw responses.

The scorer process must be unloaded first (GPU memory). Ollama is asked to unload its model afterwards (keep_alive 0).
"""
import json
import sys
import time
import urllib.request

from nimble_training import REPO_ROOT
from nimble_training.fixtures import TP_HIT_QUESTION, card_example, readme_example

URL = "http://192.168.1.20:11434"
MODEL = "nimble-v3:9b"


def post(path, body):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        raw = resp.read().decode()
    return json.loads(raw), time.perf_counter() - started


def main():
    readme = readme_example()
    cases = {
        "readme": {
            "state": readme["context"],
            "questions": {
                "priority": {"type": "choice", "instructions": readme["schema"]["priority"]["description"],
                             "criteria": readme["schema"]["priority"]["choice_descriptions"]},
                "requires_review": {"type": "noul", "instructions": readme["schema"]["requires_review"]["description"]},
            },
        },
        "card_contract_tp_hit": {
            "state": card_example(),
            "questions": {"tp_hit": {"type": "noul", "instructions": TP_HIT_QUESTION}},
        },
    }
    out = {}
    for name, body in cases.items():
        runs = []
        for i in range(6):  # first call loads the model; the rest show latency and determinism
            last = i == 5
            resp, seconds = post("/v1/systemone", {"model": MODEL, **body, **({"keep_alive": 0} if last else {})})
            runs.append({"seconds": seconds, "response": resp})
        out[name] = {"request": {"model": MODEL, **body}, "runs": runs}
        print(name, json.dumps(runs[-1]["response"]), [round(r["seconds"], 2) for r in runs])
    path = REPO_ROOT / "reports" / "phase0" / "ollama_q8_raw.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("written", path)


if __name__ == "__main__":
    sys.exit(main())
