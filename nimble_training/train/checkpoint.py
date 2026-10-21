"""Adapter checkpoint contract: `schema_config.json` next to the weights, checked by our contract module."""
import json
from pathlib import Path

from nimble_training.contract import validate_contract


def build_schema_config(base_contract, training):
    """The v3 contract (task, candidate codes/ids, prompt hashes) unchanged, plus a `training` block describing this run."""
    contract = json.loads(json.dumps(base_contract))
    contract["training"] = training
    return contract


def save_schema_config(directory, contract):
    path = Path(directory) / "schema_config.json"
    path.write_text(json.dumps(contract, indent=2) + "\n")
    return path


def check_checkpoint(directory, tokenizer):
    """Raises if the saved contract does not pass `nimble_training.contract.validate_contract`."""
    contract = json.loads((Path(directory) / "schema_config.json").read_text())
    validate_contract(contract, tokenizer)
    return contract
