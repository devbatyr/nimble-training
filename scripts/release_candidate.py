"""Release-candidate pipeline: adapter -> merged bf16 -> GGUF Q8_0 -> decision metadata -> `ollama create trading-nimble-exp:<tag>`.

  python scripts/release_candidate.py --adapter <dir with adapter_model.safetensors> --tag <tag> [--workdir models/release/<tag>] [--force]
  make release-candidate ADAPTER=<dir> TAG=<tag>

Runs on the GPU server (CPU for merge/convert; `ollama create` does not load the model). Every step is idempotent: a step with a finished marker
(`<workdir>/.done-<step>`) is skipped; `--force` redoes everything. Intermediate files stay in <workdir> (models/, not in git). Writes
<workdir>/release_report.json with sha256 of the artifacts and the tool pins. The Ollama name is always trading-nimble-exp:<tag>
(never trading-nimble:vN); the original nimble-v3:9b is only read (Modelfile, GGUF metadata).
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
PY = sys.executable


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def run(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=REPO, **kw)


class Pipeline:
    def __init__(self, args):
        self.args = args
        self.work = Path(args.workdir) if args.workdir else REPO / "models" / "release" / args.tag
        self.work = self.work if self.work.is_absolute() else REPO / self.work
        self.work.mkdir(parents=True, exist_ok=True)
        self.cfg = yaml.safe_load((REPO / "configs" / "llamacpp.yaml").read_text())
        self.times = {}

    def step(self, name, outputs, fn):
        marker = self.work / f".done-{name}"
        if marker.exists() and not self.args.force and all(Path(o).exists() for o in outputs):
            print(f"[{name}] done earlier, skipped", flush=True)
            return
        started = time.time()
        fn()
        for o in outputs:
            if not Path(o).exists():
                raise RuntimeError(f"step {name} did not produce {o}")
        marker.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        self.times[name] = round(time.time() - started, 1)

    # ---- tools: pinned llama.cpp + its converter venv (models/tools, Phase 1) ----
    def tools(self):
        llama = REPO / self.cfg["local_dir"]
        venv = REPO / self.cfg["venv"]
        if not (llama / "convert_hf_to_gguf.py").exists():
            tgz = self.work / "llama.tgz"
            urllib.request.urlretrieve(f"https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{self.cfg['commit']}", tgz)
            llama.mkdir(parents=True, exist_ok=True)
            run(["tar", "xzf", tgz, "-C", llama, "--strip-components=1"])
        if not (venv / "bin" / "python").exists():
            run(["uv", "venv", "--python", "3.12", venv])
            run(["uv", "pip", "install", "--python", venv / "bin" / "python", "-r", llama / "requirements" / "requirements-convert_hf_to_gguf.txt", "-e", llama / "gguf-py"])
        return llama, venv / "bin" / "python"

    def official_blob(self):
        out = subprocess.run(["ollama", "show", "nimble-v3:9b", "--modelfile"], capture_output=True, text=True, check=True).stdout
        return re.search(r"^FROM (.+)$", out, re.M).group(1).strip()

    def go(self):
        a = self.args
        adapter = Path(a.adapter).resolve()
        if not (adapter / "adapter_model.safetensors").exists():
            raise SystemExit(f"{adapter}: no adapter_model.safetensors")
        merged, gguf_dir = self.work / "merged-bf16", self.work / "gguf"
        exp, final = gguf_dir / "converted-q8_0.gguf", gguf_dir / f"trading-nimble-exp-{a.tag}-q8_0.gguf"
        gguf_dir.mkdir(exist_ok=True)
        llama, venv_py = self.tools()
        self.step("merge", [merged / "model.safetensors"], lambda: run([PY, "scripts/merge_adapter_bf16.py", adapter, merged], env=self.env()))
        self.step("convert", [exp], lambda: run([venv_py, llama / "convert_hf_to_gguf.py", merged, "--outtype", "q8_0", "--outfile", exp]))
        official = self.official_blob()
        self.step("metadata", [final], lambda: run([venv_py, "scripts/gguf_add_decision_metadata.py", exp, official, final]))
        name = f"trading-nimble-exp:{a.tag}"
        self.step("ollama", [final], lambda: run(["scripts/ollama_pack.sh", final, name]))
        listing = subprocess.run(["ollama", "list"], capture_output=True, text=True, check=True).stdout
        if name not in listing:
            raise RuntimeError(f"{name} is not in `ollama list`")
        report = {"tag": a.tag, "ollama_model": name, "adapter_dir": str(adapter), "adapter_sha256": sha256(adapter / "adapter_model.safetensors"),
                  "merge": "bf16, PeftModel.merge_and_unload(safe_merge=True) as in Nimble README", "llama_cpp_commit": self.cfg["commit"],
                  "official_blob": official, "artifacts": {"merged_model.safetensors": sha256(merged / "model.safetensors"),
                                                          "converted_q8_0.gguf": sha256(exp), final.name: sha256(final)},
                  "step_seconds_this_run": self.times}
        (self.work / "release_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))

    def env(self):
        import os

        return {**os.environ, "PYTHONPATH": str(REPO), "CUDA_VISIBLE_DEVICES": ""}   # CPU merge: never touches the GPU


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--tag", required=True, help="Ollama tag: model becomes trading-nimble-exp:<tag>")
    ap.add_argument("--workdir")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", args.tag):
        raise SystemExit("tag must be lowercase letters, digits, . _ -")
    Pipeline(args).go()


if __name__ == "__main__":
    main()
