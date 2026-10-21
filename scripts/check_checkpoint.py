"""Phase 4 check: a trained adapter checkpoint is read by the Phase 0 scorer and by the Phase 1 server (port 8766, never 8765).

  python scripts/check_checkpoint.py --run runs/<id> [--adapter adapter-last] [--n 20] [--split valid]
Run it inside `scripts/gpu_exclusive.sh --stop-server`: both models cannot share the GPU with the running service.
Compares p (P(true)) with `after.json` of the run; writes `checkpoint_check.json` into the run directory.
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nimble_training import REPO_ROOT  # noqa: E402
from nimble_training.noul import questions_to_schema, reach_1r_question  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--adapter", default="adapter-last")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--dataset-id", help="default: dataset_id from run_config.json")
    ap.add_argument("--port", type=int, default=8766)
    args = ap.parse_args()
    run = args.run if args.run.is_absolute() else REPO_ROOT / args.run
    config = json.loads((run / "run_config.json").read_text())
    after = json.loads((run / "after.json").read_text())["p"]
    adapter = run / args.adapter
    paths = json.loads((REPO_ROOT / "models" / "hf" / "paths.json").read_text())
    cards = {}
    for line in (REPO_ROOT / "data" / "processed" / (args.dataset_id or config["dataset_id"]) / "valid.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["id"] in after:
            cards[row["id"]] = row["context"]
    ids = sorted(cards)[: args.n]
    result = {"adapter": str(adapter), "n": len(ids), "ids": ids}

    from nimble_training.quantized_scorer import QuantizedCandidateScorer

    scorer = QuantizedCandidateScorer(paths["base"], str(adapter))
    schema, _ = questions_to_schema(reach_1r_question())
    direct = {i: scorer.score(cards[i], schema)["fields"]["reach_1r"]["scores"] for i in ids}
    direct = {i: v.get("true", v.get("B")) for i, v in direct.items()}
    result["scorer_vs_after"] = {"max_abs_dp": max(abs(direct[i] - after[i]) for i in ids)}
    del scorer
    import gc
    import torch

    gc.collect()
    torch.cuda.empty_cache()

    cfg = yaml.safe_load((REPO_ROOT / "configs" / "server.yaml").read_text())
    cfg.update(port=args.port, host="127.0.0.1", adapter_path=str(adapter), warmup_lengths=[450])
    cfg_path = run / "server_check.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    log = open(run / "server_check.log", "w")
    proc = subprocess.Popen([sys.executable, "-m", "nimble_training.server", str(cfg_path)], cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{args.port}"
    try:
        for _ in range(180):
            try:
                if urllib.request.urlopen(url + "/health", timeout=3).status == 200:
                    break
            except Exception:  # noqa: BLE001
                time.sleep(2)
        else:
            raise RuntimeError("check server did not become healthy")
        served = {}
        for i in ids:
            body = json.dumps({"model": cfg["model_name"], "state": cards[i], "questions": reach_1r_question()}).encode()
            req = urllib.request.Request(url + "/v1/systemone", data=body, headers={"Content-Type": "application/json"})
            served[i] = json.loads(urllib.request.urlopen(req, timeout=60).read())["answers"]["reach_1r"]["noul"]
        result["server_vs_after"] = {"max_abs_dp": max(abs(served[i] - after[i]) for i in ids)}
    finally:
        proc.terminate()
        proc.wait(timeout=60)
    (run / "checkpoint_check.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "ids"}))


if __name__ == "__main__":
    main()
