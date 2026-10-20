"""Download ONLY the tokenizer files of the pinned base and the adapter's schema_config.json into models/tokenizer/ (no weights).

For machines without the full models (voyager). The GPU server uses models/hf/paths.json instead.
"""
import json

import yaml
from huggingface_hub import snapshot_download

from nimble_training import REPO_ROOT

cfg = yaml.safe_load((REPO_ROOT / "configs" / "models.yaml").read_text())
root = REPO_ROOT / "models" / "tokenizer"
base = snapshot_download(cfg["base"]["repo"], revision=cfg["base"]["revision"], local_dir=root / "base",
                         allow_patterns=["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                                         "chat_template.jinja", "config.json"])
adapter = snapshot_download(cfg["adapter"]["repo"], revision=cfg["adapter"]["revision"], local_dir=root / "adapter",
                            allow_patterns=["schema_config.json"])
(root / "paths.json").write_text(json.dumps({"base": base, "adapter": adapter}, indent=2))
print(root / "paths.json")
