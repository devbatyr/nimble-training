#!/usr/bin/env bash
# Baseline A scoring is run ON the GPU server against the live trading-nimble service (localhost:8765); voyager stays light.
#   scripts/baseline_a.sh push   [dataset_id]   copy valid/test splits to the server (sha256 verified)
#   scripts/baseline_a.sh start  [dataset_id]   start (or resume) scoring in the background; log runs/phase3/score_A.log
#   scripts/baseline_a.sh status [dataset_id]   progress
#   scripts/baseline_a.sh fetch  [dataset_id]   recheck 50 ids, finalize run_info.json, copy predictions back, verify sha256
# Default dataset_id: the debug file's id. The service is never stopped.
set -euo pipefail
cmd="${1:?usage: baseline_a.sh push|start|status|fetch [dataset_id]}"
id="${2:-dataset_2026-01-01_2026-10-19_v1-384f1750f9a3-debug}"
host=arendator@192.168.1.20
remote='~/workspace/repos/nimble-training'
repo="$(cd "$(dirname "$0")/.." && pwd)"
version="$(curl -sf http://192.168.1.20:8765/health | python3 -c 'import sys,json; print(json.load(sys.stdin)["model_version"])')"
case "$cmd" in
  push)
    ssh -n "$host" "mkdir -p $remote/data/processed/$id $remote/runs/phase3"
    scp -q "$repo/data/processed/$id/valid.jsonl" "$repo/data/processed/$id/test.jsonl" "$host:$remote/data/processed/$id/"
    (cd "$repo/data/processed/$id" && sha256sum valid.jsonl test.jsonl) > /tmp/baseline_a_local.sha
    ssh -n "$host" "cd $remote/data/processed/$id && sha256sum valid.jsonl test.jsonl" | diff - /tmp/baseline_a_local.sha && echo "splits copied, sha256 match" ;;
  start)
    ssh -n "$host" "cd $remote && git pull -q --ff-only && (PYTHONPATH=. nohup python3 scripts/score_via_server.py --split-dir data/processed/$id --out-dir data/predictions/$id/$version >> runs/phase3/score_A.log 2>&1 < /dev/null &) ; sleep 2; tail -2 runs/phase3/score_A.log" ;;
  status)
    ssh -n "$host" "cd $remote && tail -3 runs/phase3/score_A.log; wc -l data/predictions/$id/$version/*.jsonl" ;;
  fetch)
    ssh -n "$host" "cd $remote && PYTHONPATH=. python3 scripts/score_via_server.py --split-dir data/processed/$id --out-dir data/predictions/$id/$version --recheck 50 && PYTHONPATH=. python3 scripts/score_via_server.py --split-dir data/processed/$id --out-dir data/predictions/$id/$version --finalize >/dev/null"
    mkdir -p "$repo/data/predictions/$id/$version"
    scp -q "$host:$remote/data/predictions/$id/$version/*" "$repo/data/predictions/$id/$version/"
    ssh -n "$host" "cd $remote/data/predictions/$id/$version && sha256sum *.jsonl run_info.json" > /tmp/baseline_a_remote.sha
    (cd "$repo/data/predictions/$id/$version" && sha256sum -c /tmp/baseline_a_remote.sha) ;;
esac
