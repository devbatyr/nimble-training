#!/usr/bin/env bash
# Build an experimental Ollama model from our GGUF with the SAME Modelfile as the official nimble-v3:9b
# (TEMPLATE {{ .Prompt }}, CAPABILITY decision, num_ctx, CC BY-NC LICENSE), only FROM replaced.
#   ollama_pack.sh <gguf> [name]      name must start with trading-nimble-exp (default trading-nimble-exp:v0-q8)
set -euo pipefail
gguf="$(realpath "$1")"
name="${2:-trading-nimble-exp:v0-q8}"
case "$name" in trading-nimble-exp*) ;; *) echo "refusing: name must start with trading-nimble-exp" >&2; exit 2 ;; esac
modelfile="$(mktemp)"
ollama show nimble-v3:9b --modelfile | sed "s#^FROM .*#FROM $gguf#" > "$modelfile"
grep -E "^(FROM|TEMPLATE|CAPABILITY|PARAMETER)" "$modelfile"
ollama create "$name" -f "$modelfile"
rm -f "$modelfile"
