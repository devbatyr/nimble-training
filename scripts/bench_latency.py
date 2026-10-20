"""Latency benchmark for a /v1/systemone endpoint (ours or Ollama's). Stdlib only: runs on voyager or the GPU server.

  bench_latency.py --url http://192.168.1.20:8765 --model trading-nimble:v0 --label A_remote --out reports/phase1/A_remote.json

Inputs: R = distinct real contexts from the debug dataset (data/phase1_contexts.jsonl; texts only, labels never read),
S = the 2K synthetic card. Question: reach_1r (contract 1.2). Times are full HTTP round trips.
"""
import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUESTION = {"reach_1r": {"type": "noul", "instructions": (
    "Дойдёт ли цена до +1R (один размер стопа в сторону прибыли) раньше, чем до stop-loss, в течение горизонта сигнала?")}}


def ask(url, model, context, keep_alive=None):
    body = {"model": model, "state": context, "questions": QUESTION}
    if keep_alive is not None:
        body["keep_alive"] = keep_alive
    req = urllib.request.Request(url + "/v1/systemone", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read())
    return time.perf_counter() - started, data["answers"]["reach_1r"]["noul"], data.get("usage", {}).get("input_tokens")


def loadavg():
    return [float(x) for x in Path("/proc/loadavg").read_text().split()[:3]]


def stats(values):
    v = sorted(values)
    q = lambda p: v[min(len(v) - 1, int(round(p * (len(v) - 1))))]
    return {"n": len(v), "p50": statistics.median(v), "p95": q(0.95), "p99": q(0.99), "max": v[-1], "mean": statistics.fmean(v)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--contexts", default=str(ROOT / "data/phase1_contexts.jsonl"))
    ap.add_argument("--synthetic", default=str(ROOT / "tests/fixtures/card_v1_synthetic_2048tok.txt"))
    ap.add_argument("--n-real", type=int, default=300)
    ap.add_argument("--n-synthetic", type=int, default=50)
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=5)
    ap.add_argument("--warm-ollama", action="store_true", help="one untimed request first (model load)")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.contexts)]
    seq, burst_pool = rows[: args.n_real], rows[args.n_real:]
    burst_pool = (burst_pool + rows)[: args.batches * args.batch_size]  # distinct where possible
    synthetic = Path(args.synthetic).read_text()
    if args.warm_ollama:
        ask(args.url, args.model, "warm up", keep_alive=None)

    load_before = loadavg()
    result = {"label": args.label, "url": args.url, "model": args.model,
              "date": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    real = [ask(args.url, args.model, r["context"]) for r in seq]
    result["R"] = {"seconds": [t for t, _, _ in real], "noul": [p for _, p, _ in real], "ids": [r["id"] for r in seq],
                   "tokens": [n for _, _, n in real], **stats([t for t, _, _ in real]),
                   "first20": stats([t for t, _, _ in real[:20]]), "first20_seconds": [t for t, _, _ in real[:20]],
                   "rest": stats([t for t, _, _ in real[20:]])}
    syn = [ask(args.url, args.model, synthetic) for _ in range(args.n_synthetic)]
    result["S"] = {"seconds": [t for t, _, _ in syn], "tokens": syn[0][2], "noul": syn[0][1], **stats([t for t, _, _ in syn])}

    batches = []
    for b in range(args.batches):
        chunk = burst_pool[b * args.batch_size:(b + 1) * args.batch_size]
        with ThreadPoolExecutor(len(chunk)) as pool:
            batches.append(sorted(t for t, _, _ in pool.map(lambda r: ask(args.url, args.model, r["context"]), chunk)))
        time.sleep(0.2)
    result["burst"] = {"batch_size": args.batch_size, "batches": batches, "max_per_batch": [b[-1] for b in batches],
                       **stats([b[-1] for b in batches]), "all": stats([t for b in batches for t in b])}
    result["client_loadavg"] = {"host": __import__("socket").gethostname(), "before": load_before, "after": loadavg()}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    for key in ("R", "S"):
        s = result[key]
        print(f"{args.label} {key}: n={s['n']} p50={s['p50']:.3f} p95={s['p95']:.3f} p99={s['p99']:.3f} max={s['max']:.3f}")
    print(f"{args.label} client loadavg (1/5/15 min) before {load_before} after {result['client_loadavg']['after']}")
    print(f"{args.label} first20: p50={result['R']['first20']['p50']:.3f} max={result['R']['first20']['max']:.3f}; "
          f"burst x{args.batch_size}: p50(max)={result['burst']['p50']:.3f} p95={result['burst']['p95']:.3f} max={result['burst']['max']:.3f}")


if __name__ == "__main__":
    main()
