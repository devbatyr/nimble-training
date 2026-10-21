"""Release pipeline mechanics without tools or models: idempotent steps, tag rules, Ollama name prefix."""
import importlib.util
import subprocess
import sys
from types import SimpleNamespace

import pytest

from nimble_training import REPO_ROOT

spec = importlib.util.spec_from_file_location("release_candidate", REPO_ROOT / "scripts" / "release_candidate.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)


def pipeline(tmp_path, force=False):
    return rc.Pipeline(SimpleNamespace(workdir=str(tmp_path), tag="t", force=force, adapter="x"))


def test_step_runs_once_and_is_skipped_afterwards(tmp_path):
    out, calls = tmp_path / "out.bin", []

    def make():
        calls.append(1)
        out.write_bytes(b"x")

    p = pipeline(tmp_path)
    p.step("merge", [out], make)
    p.step("merge", [out], make)
    assert calls == [1] and (tmp_path / ".done-merge").exists()
    out.unlink()                                  # a missing output re-runs the step
    p.step("merge", [out], make)
    assert calls == [1, 1]
    pipeline(tmp_path, force=True).step("merge", [out], make)
    assert calls == [1, 1, 1]


def test_step_must_produce_its_outputs(tmp_path):
    with pytest.raises(RuntimeError, match="did not produce"):
        pipeline(tmp_path).step("convert", [tmp_path / "missing"], lambda: None)
    assert not (tmp_path / ".done-convert").exists()


def test_tag_rules_and_missing_adapter(tmp_path):
    for tag in ("V3", "a b", "x!", "a:b"):
        r = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "release_candidate.py"), "--adapter", str(tmp_path), "--tag", tag],
                           capture_output=True, text=True)
        assert r.returncode != 0 and "tag must be" in r.stderr
    r = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "release_candidate.py"), "--adapter", str(tmp_path), "--tag", "ok",
                        "--workdir", str(tmp_path / "w")], capture_output=True, text=True)
    assert r.returncode != 0


def test_ollama_pack_refuses_non_experimental_names(tmp_path):
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"x")
    r = subprocess.run([str(REPO_ROOT / "scripts" / "ollama_pack.sh"), str(gguf), "trading-nimble:v1"], capture_output=True, text=True)
    assert r.returncode == 2 and "trading-nimble-exp" in r.stderr
