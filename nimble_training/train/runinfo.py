"""run_config.json: everything needed to reproduce a run, and the train_log.csv writer."""
import csv
import json
import subprocess
from pathlib import Path

REQUIRED_FIELDS = ("run_id", "reason", "debug", "dataset_id", "precision", "seed", "args", "example_files_sha256", "base_revision",
                   "adapter_revision", "repo_commit", "submodule_commit", "versions", "gpu", "deviations_from_reference")

LOG_COLUMNS = ("step", "loss", "ce", "lr", "grad_norm", "vram_alloc_gib", "vram_peak_gib", "step_seconds",
               "valid_log_loss", "valid_brier", "valid_n")


def git_rev(path):
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def package_versions(names=("torch", "transformers", "peft", "accelerate", "bitsandbytes", "flash-linear-attention", "causal-conv1d")):
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for name in names:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def write_run_config(path, config):
    missing = [k for k in REQUIRED_FIELDS if k not in config]
    if missing:
        raise ValueError(f"run_config lacks {missing}")
    Path(path).write_text(json.dumps(config, indent=2, sort_keys=True, default=str) + "\n")


class TrainLog:
    """Appends rows to train_log.csv; columns are fixed, missing values stay empty."""

    def __init__(self, path):
        self.path = Path(path)
        with self.path.open("w", newline="") as f:
            csv.writer(f).writerow(LOG_COLUMNS)

    def write(self, **row):
        unknown = set(row) - set(LOG_COLUMNS)
        if unknown:
            raise ValueError(f"unknown log columns {sorted(unknown)}")
        with self.path.open("a", newline="") as f:
            csv.writer(f).writerow([row.get(c, "") for c in LOG_COLUMNS])
