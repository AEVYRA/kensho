# Provenance and Attribution

**Kensho** (`検証` *experimental verification* / `見性` *seeing into true nature*)
is an independent continuation and generalization of the autonomous overnight
experiment pattern popularized by Andrej Karpathy's
[`karpathy/autoresearch`](https://github.com/karpathy/autoresearch) (March 2026, MIT License).

From `autoresearch`, Kensho inherits three foundational insights:

1. **Program the research organization in Markdown (`program.md`)** rather than
   hand-tuning model hyperparameters manually.
2. **Enforce a physical trust boundary** between the read-only evaluation harness
   and the mutable experimental code.
3. **Normalize experiments by fixed wall-clock silicon budgets** and
   representation-invariant metrics (such as bits-per-byte, `bpb`).

This repository starts a clean-room, zero-dependency Python codebase (`kensho/`)
with an independent Git history. No source code from `karpathy/autoresearch` or
`karpathy/nanochat` is vendored here; `targets/nanochat_bridge/` provides an
external adapter for users who wish to run Kensho's scientific loop over an
existing `autoresearch` checkout.

Kensho extends the single-split greedy ratchet into a falsification-driven
scientific protocol:

- Cryptographic SHA-256 sealing of the read-only oracle (`OracleTamperError`);
- Noise-floor calibration ($\hat{\sigma}_{\text{seed}}$) paired with an AST
  Minimum Description Length (MDL) complexity penalty;
- Two-chamber evaluation (`Dev` ratchet + `Sealed Holdout` audit gate with
  automatic rollback on validation overfitting);
- Multi-step `Valley-Crossing Leases` so agents can traverse 2–3 step
  architectural saddles without premature `git reset --hard` pruning;
- Horizon scaling slope ($\alpha = -d \ln L / d \ln t$) to penalize short-horizon
  sprinters that plateau or diverge on the tail of the time budget;
- Evidence-linked domain theory compilation (`laws.md`), requiring every
  confirmed invariant or falsified boundary to cite verifiable trial receipts.
