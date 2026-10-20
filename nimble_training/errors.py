"""Errors shared by the scorer and the server (kept free of torch imports)."""
import re


class PromptTooLong(ValueError):
    """The prompt exceeds the scorer's token limit. Nothing is truncated."""

    def __init__(self, tokens: int, limit: int):
        super().__init__(f"Prompt has {tokens} tokens; limit is {limit}. Nothing was truncated.")
        self.tokens, self.limit = tokens, limit

    @classmethod
    def from_nimble(cls, error: ValueError):
        """Translate Nimble's "Longest prompt has N tokens; limit is M" error, or return None."""
        match = re.search(r"has (\d+) tokens; limit is (\d+)", str(error))
        return cls(int(match.group(1)), int(match.group(2))) if match else None
