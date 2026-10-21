"""python -m nimble_training.proxy [config.yaml]"""
import logging
import sys

import uvicorn

from nimble_training.proxy.app import create_app, load_config


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    uvicorn.run(create_app(config), host=config["host"], port=config["port"], workers=1, log_level="info")


if __name__ == "__main__":
    main()
