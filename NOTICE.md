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

This repository is a clean-room, zero-dependency Python codebase (`kensho/`)
with an independent Git history. No source code from `karpathy/autoresearch` or
`karpathy/nanochat` is vendored here; `targets/nanochat_bridge/` provides an
external adapter for users who wish to run Kensho's scientific loop over an
existing `autoresearch` checkout.

Kensho `v0.2.0` extends the single-split greedy ratchet into a falsification-driven
scientific protocol:

- Cryptographic SHA-256 sealing of the read-only oracle and functional checks
  (`OracleTamperError`), with isolated ephemeral working-directory execution;
- Explicit separation of functional contract breaches (`BROKEN_INVARIANT`) from
  statistical/complexity rejections (`DISCARDED`) and runtime faults (`CRASHED`);
- Two-stage sequential Paired Common-Random-Numbers (`AB/BA` Paired CRN) gate
  with pure-stdlib Student-$t$ lower confidence bounds and AST Minimum Description
  Length (MDL) Occam penalties;
- Three-chamber generalization hierarchy (`Chamber A: Dev`, `Chamber B: Reusable
  Holdout / Thresholdout` with private vault, no-creep ceiling, and stall-breaker
  rollback, plus `Chamber C: One-Shot Post-Freeze Blind Exam`);
- Multi-step `Valley-Crossing Leases` so agents can traverse 2–3 step
  architectural saddles without premature `git reset --hard` pruning;
- Horizon scaling slope ($\alpha = -d \ln L / d \ln t$) to penalize short-horizon
  sprinters that diverge on the tail of the time budget;
- Executable Popperian domain theory compilation (`laws.md`), verifying safe AST
  `[check: <expr>]` predicates on empirical ledger receipts and rejecting
  unfalsifiable tautologies on a counterfactual boundary grid;
- Portable content-addressed `Replication Capsules` (`kensho capsule export | verify`)
  for cross-machine discovery verification (`x86_64 <-> Apple Silicon`).
