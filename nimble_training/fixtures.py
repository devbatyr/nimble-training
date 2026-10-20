"""Fixtures for tests and measurements. Synthetic cards are performance fixtures, not data."""
import json
from pathlib import Path

from nimble_training import REPO_ROOT

FIXTURES = REPO_ROOT / "tests" / "fixtures"
SYNTHETIC_HEADER = "[SYNTHETIC PERFORMANCE FIXTURE - NOT A REAL CARD - DO NOT USE FOR QUALITY METRICS]\n"
# The bare contract card is already ~590 tokens, so 512 is impossible; 7500 + prompt overhead stays under Nimble's 8192 limit.
SIZES = (2048, 4096, 7500)

# Question for the contract's `tp_hit` (contract section 1; Nimble type `boolean`, contract type `noul`).
TP_HIT_QUESTION = "Дойдёт ли цена до take-profit раньше, чем до stop-loss, в течение горизонта сигнала?"


# Question the bot asks (contract 1.2, section 1; contract type `noul` = Nimble `boolean`).
REACH_1R_INSTRUCTIONS = ("Дойдёт ли цена до +1R (один размер стопа в сторону прибыли) раньше, чем до stop-loss, "
                         "в течение горизонта сигнала?")


def reach_1r_schema() -> dict:
    return {"reach_1r": {"type": "boolean", "description": REACH_1R_INSTRUCTIONS}}


def card_example() -> str:
    return (FIXTURES / "card_v1_example.txt").read_text()


def readme_example() -> dict:
    return json.loads((FIXTURES / "readme_example.json").read_text())


def tp_hit_schema() -> dict:
    return {"tp_hit": {"type": "boolean", "description": TP_HIT_QUESTION}}


def synthetic_card(tokenizer, target_tokens: int) -> str:
    """Repeat news-like blocks inside the NEWS section until the card reaches ~target_tokens."""
    base = card_example().rstrip("\n")
    head, tail = base.split("\nMARKET SENTIMENT\n")
    extra: list[str] = []

    def render() -> str:
        return SYNTHETIC_HEADER + head + "\n" + "\n".join(extra) + "\n\nMARKET SENTIMENT\n" + tail + "\n"

    n = 0
    while len(tokenizer.encode(render(), add_special_tokens=False)) < target_tokens:
        minute = (n * 7) % 60
        extra.append(f"[2026-10-15 {(n // 60) % 24:02d}:{minute:02d} UTC] Synthetic filler event {n}: "
                     f"exchange listing update, liquidity report and funding note number {n}. (Synthetic, votes {50 + n % 40}%)")
        n += 1
    return render()


def synthetic_path(size: int) -> Path:
    return FIXTURES / f"card_v1_synthetic_{size}tok.txt"
