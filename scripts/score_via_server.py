"""Baseline A scoring: POST each row's card to the running trading-nimble server, write predictions (resumable). Stdlib only.

  score_via_server.py --splits valid test --split-dir data/processed/<id> --out-dir data/predictions/<id>/<model_version> [--url http://localhost:8765]
  score_via_server.py ... --recheck 50      # re-score 50 random ids of the output and compare p bit-for-bit (result into run_info.json)
  score_via_server.py ... --finalize        # write run_info.json: rows done/failed, wall time first->last write

Output lines: {"id", "p", "input_tokens", "model_version"}. Run it ON the GPU server (voyager is busy with trading-bot). The server is never stopped.
Stops when: model_version changes mid-run, or failed rows (after retries) exceed 0.1 % (and are >= 2).
"""
import argparse
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nimble_training.noul import reach_1r_question  # noqa: E402  (pure python, same question as training/server)


def post(url, body, timeout=60):
    req = urllib.request.Request(url + "/v1/systemone", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def score(url, model, context, retries=3):
    last = None
    for attempt in range(retries):
        try:
            data = post(url, {"model": model, "state": context, "questions": reach_1r_question()})
            return data["answers"]["reach_1r"]["noul"], data["usage"]["input_tokens"], data["model_version"]
        except Exception as exc:  # noqa: BLE001 - recorded, retried, never silently skipped
            last = repr(exc)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(last)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8765")
    ap.add_argument("--model", default="trading-nimble:v0")
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["valid", "test"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--recheck", type=int, default=0)
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--seed", type=int, default=20261021)
    args = ap.parse_args()

    health = json.loads(urllib.request.urlopen(args.url + "/health", timeout=10).read())
    version = health["model_version"]
    if not str(args.out_dir).rstrip("/").endswith(version):
        sys.exit(f"out-dir must end with the server model_version {version}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"server {args.url} model_version {version}", flush=True)
    info_path = out_dir / "run_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    if args.finalize:
        import os
        import subprocess

        splits = {}
        for split in args.splits:
            expected = sum(1 for _ in open(Path(args.split_dir) / f"{split}.jsonl"))
            done = sum(1 for _ in open(out_dir / f"{split}.jsonl"))
            errors = out_dir / f"{split}.errors.log"
            splits[split] = {"rows_in_split": expected, "predictions": done, "failed_rows_logged": sum(1 for _ in open(errors)) if errors.exists() else 0}
        first = int(subprocess.run(["stat", "-c", "%W", str(out_dir / f"{args.splits[0]}.jsonl")], capture_output=True, text=True).stdout.strip() or 0)
        last = int(os.stat(out_dir / f"{args.splits[-1]}.jsonl").st_mtime)
        info.update({"model_version": version, "splits": splits, "wall_seconds_first_to_last_write": last - first if first else None})
        info_path.write_text(json.dumps(info, indent=1) + "\n")
        print(json.dumps(info, indent=1))
        return
    attempted = failed = 0
    started = time.time()
    for split in args.splits:
        rows = [json.loads(line) for line in open(Path(args.split_dir) / f"{split}.jsonl")]
        out_path = out_dir / f"{split}.jsonl"
        if args.recheck:
            done = {json.loads(l)["id"]: json.loads(l) for l in open(out_path)}
            sample = random.Random(args.seed).sample(sorted(done), min(args.recheck, len(done)))
            context = {r["id"]: r["context"] for r in rows}
            same = 0
            for rid in sample:
                p, _, v = score(args.url, args.model, context[rid])
                same += (p == done[rid]["p"] and v == version)
            print(f"recheck {split}: {same}/{len(sample)} bit-identical p", flush=True)
            info.setdefault("recheck", {})[split] = {"checked": len(sample), "bit_identical": same, "seed": args.seed}
            info_path.write_text(json.dumps(info, indent=1) + "\n")
            continue
        done_ids = {json.loads(l)["id"] for l in open(out_path)} if out_path.exists() else set()
        errors_path = out_dir / f"{split}.errors.log"
        with open(out_path, "a", encoding="utf-8") as out:
            for i, row in enumerate(rows):
                if row["id"] in done_ids:
                    continue
                attempted += 1
                try:
                    p, tokens, v = score(args.url, args.model, row["context"])
                except RuntimeError as exc:
                    failed += 1
                    with open(errors_path, "a") as log:
                        log.write(f"{row['id']}\t{exc}\n")
                    if failed >= 2 and failed / attempted > 0.001:
                        sys.exit(f"STOP: {failed} failed of {attempted} attempted (> 0.1 %)")
                    continue
                if v != version:
                    sys.exit(f"STOP: model_version changed from {version} to {v} at {row['id']}")
                out.write(json.dumps({"id": row["id"], "p": p, "input_tokens": tokens, "model_version": v}) + "\n")
                out.flush()
                if attempted % 200 == 0:
                    rate = attempted / (time.time() - started)
                    print(f"{split} {i + 1}/{len(rows)} attempted {attempted} failed {failed} {rate:.2f} rows/s", flush=True)
        print(f"{split} done: {len(rows)} rows in split, failed this run {failed}", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
