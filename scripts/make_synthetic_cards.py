"""Generate tests/fixtures/card_v1_synthetic_<N>tok.txt (needs the Qwen tokenizer from models/hf)."""
import json

from transformers import AutoTokenizer

from nimble_training import REPO_ROOT
from nimble_training.fixtures import SIZES, synthetic_card, synthetic_path


def main() -> None:
    paths = json.loads((REPO_ROOT / "models" / "hf" / "paths.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(paths["base"])
    for size in SIZES:
        text = synthetic_card(tokenizer, size)
        synthetic_path(size).write_text(text)
        print(size, len(tokenizer.encode(text, add_special_tokens=False)))


if __name__ == "__main__":
    main()
