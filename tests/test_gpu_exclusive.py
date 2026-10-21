"""gpu_exclusive.sh against fake nvidia-smi / sudo / curl on PATH (no GPU, no systemd)."""
import os
import signal
import subprocess
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "gpu_exclusive.sh"

FAKE_NVIDIA_SMI = """#!/usr/bin/env bash
used=$(cat "$FAKE_DIR/used_mib")
case "$*" in
  *query-gpu*) echo "$used" ;;
  *query-compute-apps*) [ "$used" -gt 100 ] && echo "4242, ollama, $used MiB" ;;
esac
"""
FAKE_SUDO = """#!/usr/bin/env bash
# sudo -n systemctl <action> ollama
echo "$3" >> "$FAKE_DIR/calls.log"
case "$3" in
  stop) echo 1 > "$FAKE_DIR/used_mib" ;;
  start) echo 9000 > "$FAKE_DIR/used_mib" ;;
esac
"""
FAKE_SYSTEMCTL = """#!/usr/bin/env bash
# systemctl --user <action> <unit>
[ "$1" = "--user" ] || exit 9
echo "server-$2" >> "$FAKE_DIR/calls.log"
case "$2" in
  stop) echo 1 > "$FAKE_DIR/used_mib" ;;
  start) echo 7000 > "$FAKE_DIR/used_mib" ;;
esac
"""
FAKE_CURL = """#!/usr/bin/env bash
# `touch $FAKE_DIR/health_fail` / `ollama_fail`: the service does not answer
case "$*" in
  */health*) [ -e "$FAKE_DIR/health_fail" ] && exit 22 ;;
  */api/version*) [ -e "$FAKE_DIR/ollama_fail" ] && exit 22 ;;
esac
echo '{"version":"fake"}'
"""


@pytest.fixture
def env(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (("nvidia-smi", FAKE_NVIDIA_SMI), ("sudo", FAKE_SUDO), ("curl", FAKE_CURL), ("systemctl", FAKE_SYSTEMCTL)):
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    (tmp_path / "used_mib").write_text("9000")
    (tmp_path / "calls.log").write_text("")
    environ = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", FAKE_DIR=str(tmp_path), POLL_INTERVAL="0.05",
                   WAIT_TIMEOUT="3", SERVER_WAIT_TIMEOUT="1", SERVER_GPU_WAIT="1", GPU_EXCLUSIVE_LOG=str(tmp_path / "gpu_exclusive.log"))
    return tmp_path, environ


def calls(tmp_path):
    return (tmp_path / "calls.log").read_text().split()


def test_busy_gpu_without_flag_refuses(env):
    tmp_path, environ = env
    proc = subprocess.run([SCRIPT, "--", "bash", "-c", f"echo cmd >> {tmp_path}/calls.log"], env=environ,
                          capture_output=True, text=True)
    assert proc.returncode == 3
    assert "busy" in proc.stderr
    assert calls(tmp_path) == []  # command never ran, ollama untouched


def test_free_gpu_without_flag_runs_command(env):
    tmp_path, environ = env
    (tmp_path / "used_mib").write_text("1")
    proc = subprocess.run([SCRIPT, "--", "bash", "-c", "exit 7"], env=environ, capture_output=True, text=True)
    assert proc.returncode == 7
    assert calls(tmp_path) == []


def test_stop_ollama_order_and_exit_code(env):
    tmp_path, environ = env
    proc = subprocess.run([SCRIPT, "--stop-ollama", "--", "bash", "-c", f"echo cmd >> {tmp_path}/calls.log"],
                          env=environ, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert calls(tmp_path) == ["stop", "cmd", "start"]
    assert "unavailable for" in (tmp_path / "gpu_exclusive.log").read_text()


def test_failing_command_still_restarts_ollama(env):
    tmp_path, environ = env
    proc = subprocess.run([SCRIPT, "--stop-ollama", "--", "bash", "-c", f"echo cmd >> {tmp_path}/calls.log; exit 5"],
                          env=environ, capture_output=True, text=True)
    assert proc.returncode == 5
    assert calls(tmp_path) == ["stop", "cmd", "start"]


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_signal_during_command_restarts_ollama(env, sig):
    tmp_path, environ = env
    proc = subprocess.Popen([SCRIPT, "--stop-ollama", "--", "bash", "-c", f"echo cmd >> {tmp_path}/calls.log; sleep 30"],
                            env=environ, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    deadline = time.time() + 10
    while "cmd" not in calls(tmp_path) and time.time() < deadline:
        time.sleep(0.05)
    proc.send_signal(sig)
    proc.wait(timeout=15)
    assert proc.returncode == 128 + sig
    assert calls(tmp_path) == ["stop", "cmd", "start"]


def run_cmd(tmp_path):
    return ["bash", "-c", f"echo cmd >> {tmp_path}/calls.log"]


def test_stop_server_order(env):
    tmp_path, environ = env
    proc = subprocess.run([SCRIPT, "--stop-server", "--", *run_cmd(tmp_path)], env=environ, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert calls(tmp_path) == ["server-stop", "cmd", "server-start"]
    assert "is back (health 200)" in (tmp_path / "gpu_exclusive.log").read_text()


def test_stop_both_restores_ollama_then_server(env):
    tmp_path, environ = env
    proc = subprocess.run([SCRIPT, "--stop-ollama", "--stop-server", "--", *run_cmd(tmp_path)], env=environ,
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert calls(tmp_path) == ["server-stop", "stop", "cmd", "start", "server-start"]


def test_stop_server_failing_command_still_restarts(env):
    tmp_path, environ = env
    proc = subprocess.run([SCRIPT, "--stop-ollama", "--stop-server", "--", "bash", "-c", f"echo cmd >> {tmp_path}/calls.log; exit 9"],
                          env=environ, capture_output=True, text=True)
    assert proc.returncode == 9
    assert calls(tmp_path) == ["server-stop", "stop", "cmd", "start", "server-start"]


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_stop_server_signal_restarts_both(env, sig):
    tmp_path, environ = env
    proc = subprocess.Popen([SCRIPT, "--stop-ollama", "--stop-server", "--", "bash", "-c", f"echo cmd >> {tmp_path}/calls.log; sleep 30"],
                            env=environ, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    deadline = time.time() + 10
    while "cmd" not in calls(tmp_path) and time.time() < deadline:
        time.sleep(0.05)
    proc.send_signal(sig)
    proc.wait(timeout=15)
    assert proc.returncode == 128 + sig
    assert calls(tmp_path) == ["server-stop", "stop", "cmd", "start", "server-start"]


def test_server_only_flag_does_not_touch_ollama(env):
    tmp_path, environ = env
    subprocess.run([SCRIPT, "--stop-server", "--", *run_cmd(tmp_path)], env=environ, capture_output=True, text=True)
    assert "stop" not in calls(tmp_path) and "start" not in calls(tmp_path)


def test_server_not_back_gives_exit_5_and_a_loud_error(env):
    tmp_path, environ = env
    (tmp_path / "health_fail").write_text("")
    proc = subprocess.run([SCRIPT, "--stop-server", "--", *run_cmd(tmp_path)], env=environ, capture_output=True, text=True)
    assert proc.returncode == 5
    assert "ERROR: trading-nimble NOT BACK" in proc.stderr and calls(tmp_path) == ["server-stop", "cmd", "server-start"]


def test_ollama_not_back_gives_exit_5_and_server_is_still_started(env):
    tmp_path, environ = env
    (tmp_path / "ollama_fail").write_text("")
    proc = subprocess.run([SCRIPT, "--stop-ollama", "--stop-server", "--", *run_cmd(tmp_path)], env=environ, capture_output=True, text=True)
    assert proc.returncode == 5 and "ollama NOT BACK" in proc.stderr
    assert calls(tmp_path)[-1] == "server-start"


def test_failing_command_keeps_its_exit_code_when_service_is_not_back(env):
    tmp_path, environ = env
    (tmp_path / "health_fail").write_text("")
    proc = subprocess.run([SCRIPT, "--stop-server", "--", "bash", "-c", "exit 9"], env=environ, capture_output=True, text=True)
    assert proc.returncode == 9 and "NOT BACK" in proc.stderr


def test_server_start_waits_until_vram_drains(env):
    tmp_path, environ = env
    environ["SERVER_GPU_WAIT"] = "100"   # polls (0.05 s each in tests)
    # the command leaves 8000 MiB behind (a model Ollama keeps), released 0.6 s later
    cmd = ["bash", "-c", f"echo cmd >> {tmp_path}/calls.log; echo 8000 > {tmp_path}/used_mib; (sleep 0.6; echo 1 > {tmp_path}/used_mib) &"]
    started = time.time()
    proc = subprocess.run([SCRIPT, "--stop-server", "--", *cmd], env=environ, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "WARNING: GPU still holds" not in proc.stderr and time.time() - started >= 0.5
    assert calls(tmp_path) == ["server-stop", "cmd", "server-start"]


def test_server_start_goes_ahead_with_a_warning_when_vram_never_drains(env):
    tmp_path, environ = env
    cmd = ["bash", "-c", f"echo cmd >> {tmp_path}/calls.log; echo 8000 > {tmp_path}/used_mib"]
    proc = subprocess.run([SCRIPT, "--stop-server", "--", *cmd], env=environ, capture_output=True, text=True)
    assert "WARNING: GPU still holds 8000 MiB" in proc.stderr and calls(tmp_path)[-1] == "server-start"
