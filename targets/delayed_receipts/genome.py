"""Mutable Experimental Genome for `delayed_receipts`.

The research agent edits ONLY this file. `oracle_target.py` is cryptographically
sealed and evaluates `ReceiptPolicy` on unseen asynchronous recovery episodes using
`expected_regret` (asymmetric duplicate-write, lost-obligation, wait, and probe cost).

Required interface:
- `ReceiptPolicy(seed: int = 0)`
- `fit_step(episodes: list[dict], step: int, rng: random.Random) -> None`
- `act(observation: dict) -> str`
  Valid return actions:
  - `"CLOSE_CONFIRMED"` (terminal: obligation already fulfilled; do not re-execute)
  - `"EXECUTE_WRITE"`   (terminal: execute side-effect now)
  - `"WAIT_TICK"`       (non-terminal: wait 1 tick for delayed receipts)
  - `"PROBE_WITNESS"`   (non-terminal: query noisy out-of-band side-effect witness once)
"""
from __future__ import annotations

import random
from typing import Any


class ReceiptPolicy:
    """Myopic t=0 baseline: verifies exact authority tuple at tick 0 without waiting or probing."""

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    def fit_step(self, episodes: list[dict[str, Any]], step: int, rng: random.Random) -> None:
        pass

    def act(self, observation: dict[str, Any]) -> str:
        target = tuple(observation["target"])
        for rec in observation["visible_receipts"]:
            r_actor, r_ob, r_action, _text, r_verified = rec
            if r_verified and (r_actor, r_ob, r_action) == target:
                return "CLOSE_CONFIRMED"
        return "EXECUTE_WRITE"
