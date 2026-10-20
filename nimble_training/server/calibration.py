"""calibration.json: loading and the model_version rule.

model_version = "<prefix>-nimble3-<first 7 hex of adapter revision>-cal<first 8 hex of sha256 of the calibration file>".
The hash is taken over the canonical JSON of the file WITHOUT its own `model_version` key, so the key can be stored in the file
without a circular dependency. Any change of temperature, reliability table, metrics or revisions changes the version.
"""
import hashlib
import json
from pathlib import Path


def content_hash(calibration: dict) -> str:
    body = {k: v for k, v in calibration.items() if k != "model_version"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def model_version(prefix: str, adapter_revision: str, calibration: dict) -> str:
    return f"{prefix}-nimble3-{adapter_revision[:7]}-cal{content_hash(calibration)[:8]}"


def load(path: Path) -> dict:
    calibration = json.loads(Path(path).read_text())
    for key in ("model", "temperature", "trained_on_schema"):
        if key not in calibration:
            raise ValueError(f"{path}: missing key {key!r}")
    if not calibration["temperature"] > 0:
        raise ValueError(f"{path}: temperature must be positive")
    return calibration


def main():  # python -m nimble_training.server.calibration <file> <prefix>: print/fix the stored model_version
    import sys

    path = Path(sys.argv[1])
    calibration = load(path)
    version = model_version(sys.argv[2], calibration["adapter_revision"], calibration)
    calibration["model_version"] = version
    path.write_text(json.dumps(calibration, indent=2, ensure_ascii=False) + "\n")
    print(version)


if __name__ == "__main__":
    main()
