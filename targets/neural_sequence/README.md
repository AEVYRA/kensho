# `neural_sequence` Cartridge (PyTorch, Optional Extra)

Trains a **causal byte-level neural language model** defined in `genome.py`
within a strict wall-clock budget and evaluates cross-entropy in
representation-invariant bits-per-byte (`val_bpb = loss_nats / ln(2)`).

## Setup

```bash
pip install -e '.[neural]'   # PyTorch >= 2.2
```

The oracle auto-selects the best available device: **Apple Silicon Metal
(`mps`)**, **NVIDIA (`cuda`)**, or **`cpu`**, and covers the full 256-way
byte vocabulary including tail tokens.

## Genome Interface

`genome.py` must define a causal byte model exposing the training/evaluation
hooks used by `oracle_target.py` (see the baseline `genome.py` in this
directory for the reference implementation — a small causal conv/linear stack
trained online under the budget).

## Usage

```bash
kensho init --target neural_sequence --budget 60 \
  --paired-seeds 11,29,47 --audit-every 4 --require-law-predicates
kensho eval --hypothesis "Your falsifiable architectural hypothesis"
```

The same three-chamber protection applies: paired CRN gates, AST MDL,
`Thresholdout` holdout audits, and the one-shot blind `Exam`.
