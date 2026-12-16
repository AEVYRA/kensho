# `symbolic_compression` Cartridge (Zero External Dependencies)

Benchmarks **causal byte-level compression** under a strictly proper Shannon
scoring rule (`val_bpb`, bits-per-byte) on multi-domain corpora (code,
scientific prose, JSON telemetry).

## Problem Structure

`genome.py` implements a `BytePredictor` with a causal interface:

- `BytePredictor(seed: int = 0)`
- `fit_step(batch: bytes, step: int, rng: random.Random) -> None`
- `predict_probs(context: bytes) -> Sequence[float]` — a 256-way distribution
  over the next byte, given **only** up to 64 past bytes.
- Optional `reset_stream()` / `observe_byte(byte_val, context)`.

The oracle scores `-log2 P(stream[i])` **before** `observe_byte(stream[i])`,
so the task is strictly causal and query-pure.

## Functional Invariants (`BROKEN_INVARIANT`)

- `predict_probs` must be a pure, idempotent query: calling it twice on the
  same context without an intervening `observe_byte` must not mutate state
  (stateful-query cheating is caught as `BROKEN_INVARIANT`).
- `dev` and `holdout` chambers are generated from disjoint cryptographic
  salts and distinct surface token pools while sharing the underlying grammar —
  memorizing surface tokens does not transfer.

## Usage

```bash
kensho init --target symbolic_compression --budget 0.75 \
  --paired-seeds 11,29,47 --audit-every 4 --require-law-predicates
kensho eval --hypothesis "Your falsifiable structural hypothesis"
```

Reference result (`v0.2.0`, 40-trial campaign): `5.006990` →
`1.069727 bpb` (Dev) / `1.125834 bpb` (one-shot blind Exam).
