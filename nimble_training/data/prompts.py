"""Row -> Nimble prompt (token ids) using the adapter's prompt contract. Same code path as the server.

Context is the card text AS IS plus the contract question `reach_1r` (type noul); nothing from labels.* or decision.* is used.
The mapping noul -> Nimble schema is nimble_training.noul.questions_to_schema, shared with the server (nimble_training/server/app.py).
"""
import json
from dataclasses import dataclass
from pathlib import Path

from nimble_training import REPO_ROOT
from nimble_training.contract import validate_contract
from nimble_training.errors import PromptTooLong
from nimble_training.noul import questions_to_schema, reach_1r_question

# schema_config.json of Nimble-v3 has no `max_length`; Nimble's README falls back to 2048 and training used 2048-token examples.
DEFAULT_MAX_PROMPT_TOKENS = 2048
NO_LIMIT = 10**9


def locate():
    """(base tokenizer dir, adapter dir with schema_config.json): full models on the GPU server, else models/tokenizer/."""
    for candidate in (REPO_ROOT / "models" / "hf" / "paths.json", REPO_ROOT / "models" / "tokenizer" / "paths.json"):
        if candidate.exists():
            paths = json.loads(candidate.read_text())
            return Path(paths["base"]), Path(paths["adapter"])
    raise FileNotFoundError("tokenizer not found: run `uv run python scripts/download_tokenizer.py` (voyager) or download_models.py")


@dataclass
class Prompt:
    input_ids: list
    candidate_ids: list   # token ids of the answer codes for choices [false, true], in that order
    tokens: int


class PromptBuilder:
    CHOICES = (False, True)  # Nimble boolean choice order: code A = false, code B = true

    def __init__(self, max_prompt_tokens: int = DEFAULT_MAX_PROMPT_TOKENS):
        from transformers import AutoTokenizer

        base, adapter = locate()
        self.tokenizer = AutoTokenizer.from_pretrained(base)
        contract = json.loads((adapter / "schema_config.json").read_text())
        self.prepare = validate_contract(contract, self.tokenizer)
        self.max_prompt_tokens = max_prompt_tokens
        self.schema, problem = questions_to_schema(reach_1r_question())
        assert problem is None, problem

    def _prepare(self, context, limit):
        try:
            return self.prepare(self.tokenizer, context, self.schema, limit)
        except ValueError as error:
            raise PromptTooLong.from_nimble(error) or error

    def length(self, context) -> int:
        """Prompt length in tokens (no limit applied) - for the passport."""
        return len(self._prepare(context, NO_LIMIT).full_ids[0])

    def build(self, context) -> Prompt:
        """Prompt for training; raises PromptTooLong above max_prompt_tokens (never truncates)."""
        prepared = self._prepare(context, self.max_prompt_tokens)
        assert prepared.choices[0] == list(self.CHOICES)
        return Prompt(prepared.full_ids[0], prepared.candidate_ids[0], len(prepared.full_ids[0]))
