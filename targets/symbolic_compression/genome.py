"""Mutable Experimental Genome for `symbolic_compression`.

The research agent edits ONLY this file. `oracle_target.py` is cryptographically
sealed and evaluates `BytePredictor` on unseen bytes using bits-per-byte (`val_bpb`).

Required interface:
- `BytePredictor(seed: int = 0)`
- `fit_step(batch: bytes, step: int, rng: random.Random) -> None`
- `predict_probs(context: bytes) -> Sequence[float]`  (length 256, non-negative weights)
- Optional: `reset_stream() -> None`
- Optional: `observe_byte(byte_val: int, context: bytes) -> None`
"""
from __future__ import annotations

import random


class BytePredictor:
    """Baseline Order-0 + sparse Order-1 byte model with online exponential smoothing."""

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.unigram = [1.0] * 256
        self.unigram_total = 256.0
        self.bigram: dict[int, list[float]] = {}
        self.bigram_totals: dict[int, float] = {}
        self.mix_order1 = 0.35

    def fit_step(self, batch: bytes, step: int, rng: random.Random) -> None:
        # Subsample transitions per step to incrementally refine statistics within budget
        lr = 1.0 / (1.0 + 0.002 * step)
        stride = 2 if rng.random() < 0.5 else 3
        prev = batch[0]
        for idx in range(1, len(batch), stride):
            b = batch[idx]
            self.unigram[b] += lr
            self.unigram_total += lr
            row = self.bigram.get(prev)
            if row is None:
                row = [0.25] * 256
                self.bigram[prev] = row
                self.bigram_totals[prev] = 64.0
            row[b] += lr
            self.bigram_totals[prev] += lr
            prev = b

    def reset_stream(self) -> None:
        pass

    def predict_probs(self, context: bytes) -> list[float]:
        inv_u = 1.0 / self.unigram_total
        if not context:
            return [c * inv_u for c in self.unigram]
        prev = context[-1]
        row = self.bigram.get(prev)
        if row is None:
            return [c * inv_u for c in self.unigram]
        w1 = self.mix_order1
        w0 = 1.0 - w1
        inv_b = 1.0 / self.bigram_totals[prev]
        u = self.unigram
        return [w1 * (row[i] * inv_b) + w0 * (u[i] * inv_u) for i in range(256)]

    def observe_byte(self, byte_val: int, context: bytes) -> None:
        pass
