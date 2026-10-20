"""Official nimble-v3:9b vs our trading-nimble-exp:v0-q8 through Ollama /v1/systemone (run on the GPU server).

Same inputs for both: the contract card and N real contexts (debug dataset texts, labels unused). Models are queried
one after the other and unloaded in between (they do not fit on the GPU together). Writes reports/phase1/ollama_packaging.json.
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nimble_training.fixtures import REACH_1R_INSTRUCTIONS, card_example  # noqa: E402

URL = "http://localhost:11434"
MODELS = ["nimble-v3:9b", "trading-nimble-exp:v0-q8"]
N = 60


def call(path, body):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read())
    return data, time.perf_counter() - started


def vram(model):
    ps = json.loads(urllib.request.urlopen(URL + "/api/ps").read())
    for m in ps["models"]:
        if m["name"] == model:
            return {"size": m["size"], "size_vram": m["size_vram"]}
    return None


def main():
    rows = [json.loads(line) for line in open(ROOT / "data/phase1_contexts.jsonl")][:N]
    inputs = [("contract_card", card_example())] + [(r["id"], r["context"]) for r in rows]
    question = {"reach_1r": {"type": "noul", "instructions": REACH_1R_INSTRUCTIONS}}
    result = {"inputs": [i for i, _ in inputs], "models": {}}
    for model in MODELS:
        call("/v1/systemone", {"model": model, "state": "warm up", "questions": question})  # load
        out = {"noul": [], "tokens": [], "seconds": [], "raw_first": None}
        for i, (_, text) in enumerate(inputs):
            data, seconds = call("/v1/systemone", {"model": model, "state": text, "questions": question})
            if i == 0:
                out["raw_first"] = data
            out["noul"].append(data["answers"]["reach_1r"]["noul"])
            out["tokens"].append(data["usage"]["input_tokens"])
            out["seconds"].append(seconds)
        out["vram"] = vram(model)
        # repeat the contract card to check determinism of this build
        again = [call("/v1/systemone", {"model": model, "state": inputs[0][1], "questions": question})[0]["answers"]["reach_1r"]["noul"] for _ in range(5)]
        out["contract_card_repeats_identical"] = len(set(again + [out["noul"][0]])) == 1
        result["models"][model] = out
        call("/api/generate", {"model": model, "keep_alive": 0})
        time.sleep(3)
    a, b = (result["models"][m] for m in MODELS)
    deltas = [abs(x - y) for x, y in zip(a["noul"], b["noul"])]
    result["compare"] = {"n": len(deltas), "max_abs_delta": max(deltas), "mean_abs_delta": sum(deltas) / len(deltas),
                         "tokens_equal": a["tokens"] == b["tokens"],
                         "p50_seconds": {m: sorted(result["models"][m]["seconds"][1:])[len(deltas) // 2] for m in MODELS}}
    (ROOT / "reports/phase1/ollama_packaging.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result["compare"], indent=1))
    print("vram", {m: result["models"][m]["vram"] for m in MODELS})
    print("contract card noul:", {m: result["models"][m]["noul"][0] for m in MODELS})


if __name__ == "__main__":
    main()
