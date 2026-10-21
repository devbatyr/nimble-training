"""Phase 6 groundwork measurements: proxy + Ollama on the E04 export (run ON the GPU server with the GPU free of our v0 server:
  scripts/gpu_exclusive.sh --stop-server -- uv run python scripts/phase6_measure.py --dataset-id <id> --exp-model trading-nimble-exp:<tag>
Ollama is NOT stopped. The proxy is started here on port 8775 and stopped at the end. Stdlib HTTP only; card texts are never written to the report.
Sections: tokens (proxy usage.input_tokens vs server-v0 input_tokens, 50 cards), p_vs_official (our exp model vs nimble-v3:9b, 100 cards),
latency (single requests via proxy and straight to Ollama, 300 cards; burst of 5), swap (exp <-> nimble-v3:9b, 3 repeats each way).
"""
import argparse
import json
import random
import statistics
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from nimble_training.noul import reach_1r_question  # noqa: E402

OLLAMA, PROXY_PORT = "http://localhost:11434", 8775
OFFICIAL = "nimble-v3:9b"


def post(url, body, timeout=300):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read())
    return time.perf_counter() - started, data


def ask(base, model, context):
    seconds, data = post(base + "/v1/systemone", {"model": model, "state": context, "questions": reach_1r_question()})
    return seconds, data["answers"]["reach_1r"]["noul"], data["usage"]["input_tokens"], data


def unload_all(*models):
    """Free the VRAM Ollama keeps after the last request (keep_alive 0): the server we stopped needs the GPU back."""
    for model in (*models, OFFICIAL):
        try:
            post(OLLAMA + "/api/generate", {"model": model, "keep_alive": 0}, timeout=60)
        except Exception as exc:  # best effort: gpu_exclusive.sh also waits for the VRAM to drain
            print(f"warning: could not unload {model}: {exc}", file=sys.stderr)


def pct(values, q):
    v = sorted(values)
    return v[min(len(v) - 1, max(0, int(round(q * len(v) + 0.5)) - 1))]


def summary(values):
    return {"n": len(values), "p50": round(statistics.median(values), 4), "p95": round(pct(values, 0.95), 4), "max": round(max(values), 4), "mean": round(statistics.fmean(values), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-id", required=True)
    ap.add_argument("--exp-model", required=True)
    ap.add_argument("--v0-predictions", help="dir with valid.jsonl of baseline A (server v0); default: the only one under data/predictions/<id>/")
    ap.add_argument("--out", default="reports/phase6/measure.json")
    args = ap.parse_args()
    proc = REPO / "data" / "processed" / args.dataset_id
    cards = {}
    for line in (proc / "valid.jsonl").read_text().splitlines():
        row = json.loads(line)
        cards[row["id"]] = row["context"]
    pred_dir = Path(args.v0_predictions) if args.v0_predictions else sorted((REPO / "data" / "predictions" / args.dataset_id).iterdir())[0]
    v0 = {}
    for line in (pred_dir / "valid.jsonl").read_text().splitlines():
        r = json.loads(line)
        v0[r["id"]] = r
    ids = sorted(i for i in cards if i in v0)
    rnd = random.Random(20261021)
    sample300 = rnd.sample(ids, 300)
    ids50, ids100 = sample300[:50], sample300[:100]
    report = {"dataset_id": args.dataset_id, "exp_model": args.exp_model, "readiness": "none", "v0_predictions": str(pred_dir.name),
              "ids_rule": "seeded random sample (seed 20261021) of valid ids that have a baseline-A prediction; first 50 / 100 / 300 of one shuffle"}

    log = open(REPO / "runs" / "proxy_measure.log", "w")
    proxy = subprocess.Popen([sys.executable, "-m", "nimble_training.proxy", "configs/proxy.yaml"], cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    purl = f"http://127.0.0.1:{PROXY_PORT}"
    try:
        for _ in range(60):
            try:
                if urllib.request.urlopen(purl + "/health", timeout=3).status == 200:
                    break
            except Exception:  # noqa: BLE001
                time.sleep(1)
        else:
            raise RuntimeError("proxy did not become healthy")
        health = json.loads(urllib.request.urlopen(purl + "/health").read())
        report["proxy_model_version"] = health["model_version"]
        pmodel = health["model"]
        ask(purl, pmodel, cards[ids[0]])                                   # load the exp model into VRAM

        # 1. input tokens: proxy vs our server v0 (same tokenizer path, 4-bit scorer)
        diffs = [ask(purl, pmodel, cards[i])[2] - v0[i]["input_tokens"] for i in ids50]
        report["tokens"] = {"n": 50, "equal": sum(1 for d in diffs if d == 0), "max_abs_diff": max(abs(d) for d in diffs)}

        # 2. p vs official nimble-v3:9b (models do not fit together: all ours first, then all official)
        ours = {i: ask(OLLAMA, args.exp_model, cards[i])[1] for i in ids100}
        official = {i: ask(OLLAMA, OFFICIAL, cards[i])[1] for i in ids100}
        d = [abs(ours[i] - official[i]) for i in ids100]
        report["p_vs_official"] = {"n": 100, "mean_abs": round(statistics.fmean(d), 5), "median_abs": round(statistics.median(d), 5), "p95_abs": round(pct(d, 0.95), 5),
                                   "max_abs": round(max(d), 5), "over_0.01": sum(1 for x in d if x > 0.01), "mean_signed": round(statistics.fmean(ours[i] - official[i] for i in ids100), 5)}
        proxy_p = ask(purl, pmodel, cards[ids100[0]])[1]                   # reloads the exp model (official was loaded last)
        report["p_vs_official"]["proxy_equals_ollama_p_on_first_card"] = proxy_p == ours[ids100[0]]

        # 3. latency: singles via the proxy, the same cards straight to Ollama; burst of 5 both ways
        ask(purl, pmodel, cards[sample300[0]])
        via_proxy = [ask(purl, pmodel, cards[i])[0] for i in sample300]
        direct = [ask(OLLAMA, args.exp_model, cards[i])[0] for i in sample300]
        burst = {}
        for label, base, model in (("proxy", purl, pmodel), ("ollama_direct", OLLAMA, args.exp_model)):
            runs = []
            for k in range(5):
                batch = sample300[k * 5:(k + 1) * 5]
                started = time.perf_counter()
                with ThreadPoolExecutor(5) as pool:
                    times = list(pool.map(lambda i: ask(base, model, cards[i])[0], batch))
                runs.append({"wall": round(time.perf_counter() - started, 4), "max_single": round(max(times), 4)})
            burst[label] = {"repeats": 5, "wall_mean": round(statistics.fmean(r["wall"] for r in runs), 4), "wall_max": max(r["wall"] for r in runs), "runs": runs}
        report["latency_s"] = {"proxy_single": summary(via_proxy), "ollama_direct_single": summary(direct),
                               "proxy_overhead_p50": round(statistics.median(via_proxy) - statistics.median(direct), 4), "burst5": burst}

        # 4. model swap in Ollama: first answer after switching (cold load) vs a warm answer, 3 repeats each direction
        swap = {"to_official": [], "to_exp": []}
        ask(OLLAMA, args.exp_model, cards[ids[0]])
        for _ in range(3):
            swap["to_official"].append(round(ask(OLLAMA, OFFICIAL, cards[ids[0]])[0], 3))
            swap["to_exp"].append(round(ask(OLLAMA, args.exp_model, cards[ids[0]])[0], 3))
        warm = [round(ask(OLLAMA, args.exp_model, cards[ids[0]])[0], 3) for _ in range(3)]
        report["swap_s"] = {**swap, "warm_exp_for_reference": warm, "mean_to_official": round(statistics.fmean(swap["to_official"]), 3), "mean_to_exp": round(statistics.fmean(swap["to_exp"]), 3)}
    finally:
        proxy.terminate()
        proxy.wait(timeout=30)
        unload_all(args.exp_model)
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
