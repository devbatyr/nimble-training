#!/usr/bin/env bash
# Run a command with the GPU to itself.
#
#   gpu_exclusive.sh [--stop-ollama] [--threshold-mib N] -- <command...>
#
# Without --stop-ollama: refuse (exit 3, command not started) if GPU memory in use exceeds the threshold.
# With --stop-ollama: stop the Ollama service, wait for the GPU to free up, run the command, and ALWAYS start Ollama
# again (success, failure, SIGINT, SIGTERM). Exit code is the command's (128+N when it died from signal N).
# Environment (for tests): GPU_EXCLUSIVE_LOG, OLLAMA_URL, POLL_INTERVAL, WAIT_TIMEOUT.
set -u
set -m  # background job gets its own process group, so SIGINT can be forwarded to it

THRESHOLD_MIB=500
STOP_OLLAMA=0
OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"
POLL_INTERVAL="${POLL_INTERVAL:-1}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-60}"
LOG="${GPU_EXCLUSIVE_LOG:-$(cd "$(dirname "$0")/.." && pwd)/runs/gpu_exclusive.log}"

log() {
    local line
    line="$(date '+%Y-%m-%d %H:%M:%S') gpu_exclusive[$$]: $*"
    echo "$line" >&2
    mkdir -p "$(dirname "$LOG")" 2>/dev/null && echo "$line" >> "$LOG"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --stop-ollama) STOP_OLLAMA=1; shift ;;
        --threshold-mib) THRESHOLD_MIB="$2"; shift 2 ;;
        --) shift; break ;;
        *) echo "usage: $0 [--stop-ollama] [--threshold-mib N] -- <command...>" >&2; exit 2 ;;
    esac
done
[ $# -gt 0 ] || { echo "usage: $0 [--stop-ollama] [--threshold-mib N] -- <command...>" >&2; exit 2; }

gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; }

describe_gpu_users() {
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | sed 's/^/  /' >&2
}

wait_gpu_free() {
    local waited=0 used
    while :; do
        used="$(gpu_used_mib)"
        [ "${used:-999999}" -le "$THRESHOLD_MIB" ] && return 0
        [ "$waited" -ge "$WAIT_TIMEOUT" ] && return 1
        sleep "$POLL_INTERVAL"; waited=$((waited + 1))
    done
}

OLLAMA_STOPPED=0
STOPPED_AT=0
start_ollama() {
    [ "$OLLAMA_STOPPED" -eq 1 ] || return 0
    OLLAMA_STOPPED=0
    log "starting ollama"
    sudo -n systemctl start ollama || log "WARNING: systemctl start ollama failed"
    local waited=0
    until curl -sf "$OLLAMA_URL/api/version" >/dev/null 2>&1; do
        if [ "$waited" -ge "$WAIT_TIMEOUT" ]; then log "WARNING: ollama did not answer /api/version within ${WAIT_TIMEOUT}s"; return; fi
        sleep "$POLL_INTERVAL"; waited=$((waited + 1))
    done
    log "ollama is back, unavailable for $(( $(date +%s) - STOPPED_AT ))s"
}

CHILD=0
RC=0
forward() {  # $1 = signal name, $2 = signal number
    log "caught SIG$1, forwarding to the command"
    [ "$CHILD" -ne 0 ] && kill -"$1" -- "-$CHILD" 2>/dev/null
    [ "$CHILD" -ne 0 ] && wait "$CHILD" 2>/dev/null
    RC=$((128 + $2))
    exit "$RC"
}
trap start_ollama EXIT
trap 'forward INT 2' INT
trap 'forward TERM 15' TERM

used="$(gpu_used_mib)"
if [ "$STOP_OLLAMA" -eq 0 ]; then
    if [ "${used:-999999}" -gt "$THRESHOLD_MIB" ]; then
        log "REFUSED: GPU is busy (${used} MiB in use, threshold ${THRESHOLD_MIB} MiB). Processes:"
        describe_gpu_users
        log "Free it, or pass --stop-ollama if Ollama is the user."
        exit 3
    fi
else
    log "stopping ollama (GPU in use: ${used} MiB)"
    STOPPED_AT="$(date +%s)"
    OLLAMA_STOPPED=1
    sudo -n systemctl stop ollama || { log "ERROR: could not stop ollama"; exit 4; }
    if ! wait_gpu_free; then
        log "REFUSED: GPU still busy after stopping ollama ($(gpu_used_mib) MiB). Processes:"
        describe_gpu_users
        exit 3
    fi
fi

log "running: $*"
"$@" &
CHILD=$!
wait "$CHILD"
RC=$?
CHILD=0
log "command finished with exit code $RC"
exit "$RC"
