#!/usr/bin/env bash
# Run a command with the GPU to itself.
#
#   gpu_exclusive.sh [--stop-ollama] [--stop-server] [--threshold-mib N] -- <command...>
#
# Without a --stop-* flag: refuse (exit 3, command not started) if GPU memory in use exceeds the threshold.
# --stop-ollama: stop the Ollama system service (sudo -n systemctl).  --stop-server: stop our user service
# trading-nimble (systemctl --user, no sudo). Then wait for the GPU to free up, run the command, and ALWAYS start
# what was stopped again (success, failure, SIGINT, SIGTERM): Ollama first, then our server (waits for /health = 200).
# Before the server starts again it waits (SERVER_GPU_WAIT s) until GPU memory is back under the threshold, so that a model
# Ollama still holds does not make the load fail with OOM.
# Exit code is the command's (128+N when it died from signal N); if the command succeeded but a stopped service did not come
# back (Ollama not answering, server /health not 200) the exit code is 5 and the log says "ERROR: ... NOT BACK".
# Environment (for tests): GPU_EXCLUSIVE_LOG, OLLAMA_URL, SERVER_URL, SERVER_UNIT, POLL_INTERVAL, WAIT_TIMEOUT, SERVER_WAIT_TIMEOUT.
set -u
set -m  # background job gets its own process group, so SIGINT can be forwarded to it

THRESHOLD_MIB=500
STOP_OLLAMA=0
STOP_SERVER=0
SERVER_URL="${SERVER_URL:-http://localhost:8765}"
SERVER_UNIT="${SERVER_UNIT:-trading-nimble}"
SERVER_WAIT_TIMEOUT="${SERVER_WAIT_TIMEOUT:-240}"  # model load + warm-up
SERVER_GPU_WAIT="${SERVER_GPU_WAIT:-120}"          # VRAM drain before the server starts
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
        --stop-server) STOP_SERVER=1; shift ;;
        --threshold-mib) THRESHOLD_MIB="$2"; shift 2 ;;
        --) shift; break ;;
        *) echo "usage: $0 [--stop-ollama] [--stop-server] [--threshold-mib N] -- <command...>" >&2; exit 2 ;;
    esac
done
[ $# -gt 0 ] || { echo "usage: $0 [--stop-ollama] [--stop-server] [--threshold-mib N] -- <command...>" >&2; exit 2; }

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
        if [ "$waited" -ge "$WAIT_TIMEOUT" ]; then log "ERROR: ollama NOT BACK: no answer on /api/version within ${WAIT_TIMEOUT}s"; RESTORE_FAILED=1; return; fi
        sleep "$POLL_INTERVAL"; waited=$((waited + 1))
    done
    log "ollama is back, unavailable for $(( $(date +%s) - STOPPED_AT ))s"
}

SERVER_STOPPED=0
SERVER_STOPPED_AT=0
start_server() {
    [ "$SERVER_STOPPED" -eq 1 ] || return 0
    SERVER_STOPPED=0
    local drained=0
    while [ "${drained}" -lt "$SERVER_GPU_WAIT" ] && [ "$(gpu_used_mib)" -gt "$THRESHOLD_MIB" ]; do
        sleep "$POLL_INTERVAL"; drained=$((drained + 1))
    done
    if [ "$(gpu_used_mib)" -gt "$THRESHOLD_MIB" ]; then
        log "WARNING: GPU still holds $(gpu_used_mib) MiB after ${SERVER_GPU_WAIT}s; starting $SERVER_UNIT anyway (it exits on a failed load and systemd retries)"
        describe_gpu_users
    fi
    log "starting $SERVER_UNIT"
    systemctl --user start "$SERVER_UNIT" || log "ERROR: systemctl --user start $SERVER_UNIT failed"
    local waited=0
    until curl -sf "$SERVER_URL/health" >/dev/null 2>&1; do
        if [ "$waited" -ge "$SERVER_WAIT_TIMEOUT" ]; then log "ERROR: $SERVER_UNIT NOT BACK: /health not 200 within ${SERVER_WAIT_TIMEOUT}s (systemctl --user status $SERVER_UNIT)"; RESTORE_FAILED=1; return; fi
        sleep "$POLL_INTERVAL"; waited=$((waited + 1))
    done
    log "$SERVER_UNIT is back (health 200), unavailable for $(( $(date +%s) - SERVER_STOPPED_AT ))s"
}

RESTORE_FAILED=0
restore() {
    local rc=$?
    start_ollama; start_server
    if [ "$RESTORE_FAILED" -eq 1 ]; then
        log "ERROR: a stopped service did not come back; exit code ${rc/#0/5}"
        trap - EXIT
        exit "${rc/#0/5}"
    fi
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
trap restore EXIT
trap 'forward INT 2' INT
trap 'forward TERM 15' TERM

used="$(gpu_used_mib)"
if [ "$STOP_OLLAMA" -eq 0 ] && [ "$STOP_SERVER" -eq 0 ]; then
    if [ "${used:-999999}" -gt "$THRESHOLD_MIB" ]; then
        log "REFUSED: GPU is busy (${used} MiB in use, threshold ${THRESHOLD_MIB} MiB). Processes:"
        describe_gpu_users
        log "Free it, or pass --stop-ollama / --stop-server if one of them is the user."
        exit 3
    fi
else
    log "stopping services (GPU in use: ${used} MiB)"
    if [ "$STOP_SERVER" -eq 1 ]; then
        SERVER_STOPPED_AT="$(date +%s)"
        SERVER_STOPPED=1
        systemctl --user stop "$SERVER_UNIT" || { log "ERROR: could not stop $SERVER_UNIT"; exit 4; }
    fi
    if [ "$STOP_OLLAMA" -eq 1 ]; then
        STOPPED_AT="$(date +%s)"
        OLLAMA_STOPPED=1
        sudo -n systemctl stop ollama || { log "ERROR: could not stop ollama"; exit 4; }
    fi
    if ! wait_gpu_free; then
        log "REFUSED: GPU still busy after stopping services ($(gpu_used_mib) MiB). Processes:"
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
