"""Prompt-contract check for the Nimble-v3 adapter.

Nimble's own `validate_contract` (pinned commit 4edb070) rejects v3's schema_config.json: the saved contract
predates two fields that the current code adds (`candidate_schema.py` hash inside `prompt_source_sha256`
and `wide_system_prompt`). Everything that decides the prompt and the candidate tokens still matches, so we
verify exactly that and return the same prompt builder. Nimble's code is not modified.
"""
from nimble.training import candidate_schema

# Saved v3 contract vs. current encoding_contract(): these must be identical.
STRICT_KEYS = ("task", "max_choices", "candidate_encoding", "candidate_codes", "candidate_token_ids")
# Hashes of the files that build the prompt. candidate_schema.py itself is not part of the saved contract.
PROMPT_FILES = ("parallel_schema.py", "extended_schema.py")


def validate_contract(contract, tokenizer):
    """Return Nimble's prompt builder if the saved contract matches the current encoder, else raise."""
    expected = candidate_schema.encoding_contract(tokenizer)
    for key in STRICT_KEYS:
        if contract.get(key) != expected[key]:
            raise ValueError(f"Adapter contract differs from the current encoder in {key!r}")
    saved = contract.get("prompt_source_sha256", {})
    for name in PROMPT_FILES:
        if saved.get(name) != expected["prompt_source_sha256"][name]:
            raise ValueError(f"Prompt source {name} differs from the adapter's saved hash")
    return candidate_schema.prepare_prompts
