"""uv run python -m nimble_training.metrics baselines <dataset.jsonl> [--debug] [--model-version V] [--bootstrap 1000]"""
import argparse
import sys
from pathlib import Path

from nimble_training.data.pipeline import PipelineError
from nimble_training.metrics import baselines


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nimble_training.metrics", description=__doc__)
    ap.add_argument("command", choices=["baselines"])
    ap.add_argument("dataset")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--model-version")
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args(argv)
    try:
        baselines.run(Path(args.dataset), args.debug, args.model_version, args.bootstrap)
        return 0
    except PipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
