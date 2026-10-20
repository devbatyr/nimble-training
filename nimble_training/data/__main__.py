"""uv run python -m nimble_training.data <validate|propose-split|all> <dataset.jsonl> [--debug]"""
import argparse
import json
import sys

from nimble_training.data import passport as passport_mod
from nimble_training.data import pipeline
from nimble_training.data.validate import FormatError


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nimble_training.data", description=__doc__)
    ap.add_argument("command", choices=["validate", "propose-split", "all"])
    ap.add_argument("dataset")
    ap.add_argument("--debug", action="store_true", help="accept a format 1.0 file (derives group_id/reach_1r; every output is marked debug)")
    ap.add_argument("--max-error-rate", type=float, default=0.01)
    ap.add_argument("--net-r-tolerance", type=float, default=1e-6)
    ap.add_argument("--force", action="store_true", help="propose-split: overwrite an existing split config")
    args = ap.parse_args(argv)
    try:
        if args.command == "all":
            pipeline.run_all(args.dataset, args.debug, args.max_error_rate, args.net_r_tolerance)
            return 0
        rows, report, sha = pipeline.load_dataset(args.dataset, args.debug, args.max_error_rate, args.net_r_tolerance)
        if args.command == "validate":
            print(json.dumps(report.to_json(), indent=1, ensure_ascii=False))
        else:
            ds_id = passport_mod.dataset_id(args.dataset, sha)
            print(pipeline.propose_split_config(rows, ds_id, sha, args.debug, overwrite=args.force))
        return 0
    except FormatError as exc:
        print(f"REJECTED: {exc}", file=sys.stderr)
        return 2
    except pipeline.PipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
