"""python -m nimble_training.server [config.yaml]"""
import json
import logging
import os
import sys

import uvicorn

from nimble_training import REPO_ROOT
from nimble_training.server.app import create_app, load_config
from nimble_training.server.warmup import warmup


def scorer_factory(config):
    from nimble_training.quantized_scorer import QuantizedCandidateScorer  # imports torch: only on the GPU server

    paths = json.loads((REPO_ROOT / "models" / "hf" / "paths.json").read_text())
    return QuantizedCandidateScorer(config["base_path"] or paths["base"], config["adapter_path"] or paths["adapter"],
                                    max_input_tokens=config["max_input_tokens"], temperature=config["temperature"])


def exit_on_startup_failure(exc):
    """A server that could not load its model must not sit there answering 503: exit so that Restart=on-failure retries."""
    logging.getLogger("nimble_training.server").error("model did not load (%r): exiting with code 3", exc)
    logging.shutdown()
    os._exit(3)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    from nimble_training.server import calibration

    config["temperature"] = calibration.load(config["calibration_path"])["temperature"]
    app = create_app(config, scorer_factory=scorer_factory, warmup=warmup, on_startup_failure=exit_on_startup_failure)
    uvicorn.run(app, host=config["host"], port=config["port"], workers=1, log_level="info")


if __name__ == "__main__":
    main()
