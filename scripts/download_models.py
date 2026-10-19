"""Download the pinned Nimble-v3 adapter and its pinned Qwen3.5-9B base into models/hf (idempotent)."""
import hashlib
import json
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

from nimble_training import REPO_ROOT


def main() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "models.yaml").read_text())
    root = REPO_ROOT / cfg["local_dir"]
    root.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key in ("adapter", "base"):
        repo, rev = cfg[key]["repo"], cfg[key]["revision"]
        paths[key] = snapshot_download(repo, revision=rev, cache_dir=root)  # skips files already present
        print(f"{key}: {repo}@{rev} -> {paths[key]}")

    contract = json.loads((Path(paths["adapter"]) / "schema_config.json").read_text())
    assert contract["model"] == cfg["base"]["repo"], contract["model"]
    assert contract["revision"] == cfg["base"]["revision"], contract["revision"]

    from transformers import AutoTokenizer

    from nimble_training.contract import validate_contract

    adapter_file = Path(paths["adapter"]) / "adapter_model.safetensors"
    sha = hashlib.sha256(adapter_file.read_bytes()).hexdigest()
    print(f"adapter_model.safetensors sha256 {sha}")
    (root / "paths.json").write_text(json.dumps({**paths, "adapter_sha256": sha}, indent=2))

    validate_contract(contract, AutoTokenizer.from_pretrained(paths["base"]))
    print("validate_contract (nimble_training.contract): ok")


if __name__ == "__main__":
    main()
