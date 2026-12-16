# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] — 2026-12-14

### Added

- **Two-stage sequential Paired CRN gate** (`AB/BA` common random numbers,
  `kensho/stats.py`): fast single-seed screen, then balanced interleaved
  paired evaluation with pure-stdlib Student-$t$ lower confidence bounds and
  an AST MDL complexity penalty.
- **Three-chamber generalization hierarchy:** Chamber B Reusable Holdout
  (`Thresholdout` with HMAC-keyed Laplace jitter, No-Creep ceiling, Stall-Breaker
  audit, private `0600` `.kensho/holdout_vault.json` with zero float leakage
  into agent-readable receipts) plus a strictly one-shot, post-freeze
  Chamber C (`kensho exam`).
- **Orthogonal verdict separation:** `BROKEN_INVARIANT` (functional contract
  breach) vs `DISCARDED` (statistical/MDL/horizon rejection) vs `CRASHED`.
- **Executable Popperian laws** in `laws.md` (`<= 16 KB`): safe whitelist AST
  interpreter for `[check: <expr>]`, ledger citation checks, and an
  anti-tautology counterfactual grid (`kensho verify-laws --require-predicates`).
- **Portable Replication Capsules** (`kensho capsule export | verify`,
  schema `kensho-replication-capsule/v2`): content-addressed, zero-private-path
  cross-machine verification via live interleaved `AB/BA` Paired CRN.
- New zero-dependency cartridge **`targets/delayed_receipts/`**: sequential
  decision attribution under delayed/dropped/foreign/unverified receipts
  (expected risk `~0.525` -> `< 0.155`).
- Workspace introspection via `kensho status` (anchors, noise floor, remaining
  Chamber B budget, exam lock, theory health).

### Results (`symbolic_compression`, `0.75 s`/trial budget, paired seeds `11, 29, 47`)

- 40-trial autonomous campaign: `5.006990` -> **`1.069727 bpb` (Dev)**,
  **`1.165468 bpb` (sealed Holdout)**, **`1.163089 bpb` (capsule replication on
  fresh seeds `101, 103, 107, 109`, `REPLICATED`, `p < 10^-6`)**,
  **`1.125834 bpb` (one-shot blind `Exam`, `t = 634.55`)**; champion genome
  `970` AST nodes; `12/12` executable laws verified.
- Equal-CPU 4-mode ablation (24 starts): surviving FDR **`13.64%`** vs
  `66.06%` / `64.08%` (greedy autoresearch) / `48.15%` (v0.1.0); broken
  functional invariants **`0/24`** vs `83.3-87.5%` / `25.0%`.
- **19/19** tests PASS, including the adversarial red-team suite; 29 files
  clean-room checked with 0 private paths.

## [0.1.0] — 2026-12-11

Initial public release: a falsification-driven ratchet over the
`karpathy/autoresearch` pattern — SHA-256-sealed read-only oracle, docstring-exempt
AST MDL penalty, horizon scaling slope, valley-crossing leases, two-chamber
`Dev` + sealed `Holdout` with automatic `HOLDOUT_ROLLBACK`, and verifiable
`laws.md` (`<= 16 KB`). `symbolic_compression`: `5.007` -> `1.503405 bpb`.
9/9 tests PASS.

[0.2.0]: https://github.com/AEVYRA/kensho/releases/tag/v0.2.0
[0.1.0]: https://github.com/AEVYRA/kensho/releases/tag/v0.1.0
