# Contributing to Kensho

Thank you for contributing to **Kensho** (`検証` / `見性`).

## Design Principles

1. **Zero-Dependency Core:** Everything inside `kensho/` must run on Python 3.11+ standard library alone. Domain-specific ML libraries (such as PyTorch) belong strictly in optional extras (`[neural]`) and target cartridges under `targets/`.
2. **Fail-Closed Trust Boundaries:** Any change touching `kensho/oracle.py`, `kensho/ratchet.py`, or `kensho/laws.py` must preserve cryptographic SHA-256 oracle sealing, causal evaluation isolation, and deterministic rollback invariants.
3. **Small enough to hold in one head:** Prefer clear data structures and explicit equations over framework abstraction layers. If a feature adds 300 lines of plumbing without strengthening falsifiability, leave it out.

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

Every pull request should pass all unit tests with zero warnings and include a deterministic test covering any new ratchet rule or target cartridge.

## Adding a New Target Cartridge

A Kensho target cartridge in `targets/<name>/` needs only two files:

- `oracle_target.py`: accepts `--genome <path>`, `--chamber dev|holdout`, `--seed <int>`, and `--budget-seconds <float>`, and prints a single final JSON line:
  ```json
  {"metric": "val_bpb", "loss": 2.3412, "steps": 420, "elapsed_s": 2.51, "curve": [[0.4, 2.91], [1.2, 2.52], [2.0, 2.34]]}
  ```
- `genome.py`: clean, minimal baseline solution that an autonomous agent can understand in 30 seconds and improve over dozens of falsifiable experiments.
