# Kensho (`検証` / `見性`) `v0.2.0`

**Falsification-Driven Autonomous Research Loop — Two-Stage Paired CRN Gates, Three-Chamber Generalization (`Dev` + Reusable Holdout `Thresholdout` + One-Shot Blind `Exam`), Functional Invariant Separation, Executable Popperian Laws, and Portable Replication Capsules.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Core Dependencies: 0](https://img.shields.io/badge/Core_Dependencies-0_(stdlib)-2ea44f.svg)](pyproject.toml)
[![Tests](https://github.com/AEVYRA/kensho/actions/workflows/tests.yml/badge.svg)](https://github.com/AEVYRA/kensho/actions/workflows/tests.yml)
[![Release](https://img.shields.io/github/v/release/AEVYRA/kensho)](https://github.com/AEVYRA/kensho/releases)

> *`検証` (kenshō) — experimental verification and falsification.*
> *`見性` (kenshō) — seeing directly into underlying structure rather than surface noise.*

**[Русское руководство (`docs/guide-ru.md`)](docs/guide-ru.md)** · **[Math & Formal Invariants (`docs/math-and-invariants.md`)](docs/math-and-invariants.md)** · **[Agent Protocol (`program.md`)](program.md)** · **[Changelog](CHANGELOG.md)**

---

## Why Kensho Exists

Andrej Karpathy's [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch) demonstrated a clean pattern for autonomous AI science: freeze the evaluation harness, give a coding agent a single mutable file under a fixed wall-clock budget, program the loop in `program.md`, and ratchet forward whenever `val_bpb` improves.

Across **dozens to hundreds of overnight autonomous mutations**, however, seven structural failure modes emerge. Kensho `v0.2.0` resolves each with a zero-dependency formal invariant:

| Failure Mode in Greedy Single-Split Ratchets | How **Kensho `v0.2.0`** Solves It |
|---|---|
| **1. Seed Noise & Unpaired Variance Dilemma:** Single-seed greedy loops latch onto lucky draws (Winner's Curse), while unpaired multi-seed $\sigma_{\text{seed}}$ gates become overly conservative and reject genuine improvements. | **Two-Stage Paired CRN Gate (`kensho/stats.py`):** Fast 1-seed Stage-1 screen rejects crashes and regressions immediately; promising candidates escalate to balanced `AB/BA` Common Random Numbers across $M$ paired seeds, testing one-sided Student-$t$ lower confidence bounds ($\operatorname{LCB}_{1-\alpha} \ge 0$) with exact stdlib incomplete-beta quantiles. |
| **2. Adaptive Validation Overfitting & Ratchet Creep:** Repeatedly querying even a second holdout split leaks adaptive information and permits cumulative $+\tau$ drift. | **Three-Chamber Hierarchy (`Dev` + `Thresholdout` + One-Shot `Exam`):** Chamber B isolates continuous holdout scalars inside `.kensho/holdout_vault.json` (`0600`), enforces a **No-Creep Ceiling**, HMAC-keyed **`Thresholdout`** generalization-gap checks with query-budget accounting, and a **Stall-Breaker Audit** against poisoned Dev spikes. Chamber C (`kensho exam`) performs a strictly **one-shot** post-freeze evaluation and permanently locks the workspace. |
| **3. Reward-Hacking via Broken Task Contracts:** Optimizers lower scalar loss by violating query purity, authority isolation, or latency SLAs. | **Orthogonal `BROKEN_INVARIANT` Verdict:** Separates functional contract violations (`BROKEN_INVARIANT`) from statistical/MDL rejections (`DISCARDED`) and runtime faults (`CRASHED`), supporting both inline oracle `"invariants"` and sealed `--checks` scripts. |
| **4. Local-Optima Trapping (`git reset --hard`):** Multi-step refactors often traverse a temporary loss valley before paying off. | **Valley-Crossing Leases (`kensho lease start --steps 2..3`):** Bounded multi-step credit within corridor $\delta_{\text{valley}}$ (`LEASE_STEP` $\to$ `LEASE_MERGED` or atomic `LEASE_PRUNED` rollback). |
| **5. Complexity Creep & Short-Horizon "Sprinters":** Micro-gains bought via `+200` lines of brittle heuristics or schedules that diverge late in the window. | **Docstring-Exempt AST MDL Penalty + Horizon Scaling Slope ($\alpha = -d\ln L / d\ln t$):** Penalizes extra AST nodes while keeping docstrings free, and rejects diverging budget tails (`diverging_tail = true`). |
| **6. Prose-Only Memory & Vacuous Claims:** Textual notes rot or state unfalsifiable truisms unconnected to measurements. | **Executable Popperian Laws (`laws.md`, `<= 16 KB`):** Safe whitelist AST evaluator (`0` `eval()`/`exec()`) checks `[check: <expr>]` on cited ledger receipts AND tests a counterfactual boundary grid to reject non-falsifiable tautologies (`kensho verify-laws --require-predicates`). |
| **7. Non-Reproducible Local Claims:** Hardware or clock differences make discoveries hard to verify across machines (`x86_64 <-> Apple Silicon`). | **Portable Replication Capsules (`kensho capsule export | verify`):** Self-contained, SHA-256 content-addressed capsules re-run interleaved `AB/BA` Paired CRN and re-verify bundled `[check: ...]` laws on the receiving machine. |

---

## Architecture (`v0.2.0`)

```text
                       ┌──────────────────────────────────────────┐
                       │  program.md  (Research Protocol)         │
                       │  laws.md     (<=16KB Executable Theory)  │
                       └────────────────────┬─────────────────────┘
                                            │ reads & compiles `[check: ...]`
                                            ▼
                       ┌──────────────────────────────────────────┐
                       │            Autonomous Agent              │
                       │       edits ONLY mutable `genome.py`     │
                       └────────────────────┬─────────────────────┘
                                            │ `kensho eval --hypothesis "..."`
                                            ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│                    Kensho v0.2.0 Falsification Ratchet (`kensho/`)                │
│                                                                                   │
│  1. SHA-256 Seal Check ──► `seal.json` verifies `oracle_target.py` & `checks`     │
│  2. Stage 1 Screen     ──► 1-seed `dev` run: catch `CRASHED`, `BROKEN_INVARIANT`, │
│                            diverging tail (α < -0.015), or clear regression       │
│  3. Stage 2 Paired CRN ──► Balanced `AB/BA` common-seed differencing + AST MDL:   │
│                            mean(d) >= Δ_min  AND  Student-t LCB_{1-α}(d) >= 0     │
│  4. Chamber B Vault    ──► Private `Thresholdout` + No-Creep Ceiling + Stall      │
│     (`holdout`)            Breaker (`VERIFIED_ANCHOR` or `HOLDOUT_ROLLBACK`)      │
│  5. Chamber C (`exam`) ──► One-shot post-freeze blind Exam + Replication Capsule  │
└───────────────────────────────────────────────────────────────────────────────────┘
```

---

## Installation & Requirements

- **Python 3.11+** (developed and CI-tested on 3.11 / 3.12 / 3.13).
- **Core: zero external dependencies** — the whole `kensho/` package runs on the standard library alone.
- Optional extras: `pip install -e '.[neural]'` adds PyTorch ≥ 2.2 for the
  `targets/neural_sequence/` cartridge; `pip install -e '.[dev]'` adds pytest.

```bash
pip install -e .        # core (stdlib only)
```

---

## 60-Second Quickstart (Zero Dependencies, Python 3.11+ Stdlib Only)

```bash
git clone https://github.com/AEVYRA/kensho.git
cd kensho
pip install -e .

# 1. Initialize workspace with Paired CRN seeds (11,29,47) and SHA-256 oracle seal
kensho init --target symbolic_compression --budget 0.75 --paired-seeds 11,29,47 --audit-every 4 --require-law-predicates

# 2. Inspect anchors, paired seeds, Chamber B holdout budget, and theory status
kensho status

# 3. After iterative `kensho eval` discoveries and `kensho verify-laws --require-predicates`:
kensho capsule export --out capsule-champion.json
kensho exam
```

---

## Empirical Benchmark Breakthrough (`symbolic_compression`, `0.75s` Wall-Clock Budget)

### Results at a glance (`v0.2.0` vs `v0.1.0`, `0.75s`/trial, paired seeds `11, 29, 47`)

| Split / Chamber | Baseline | `v0.1.0` | **`v0.2.0` champion** |
|---|---:|---:|---:|
| Chamber A: `Dev` | `5.006990 bpb` | `1.503405 bpb` | **`1.069727 bpb`** |
| Chamber B: sealed `Holdout` | `5.007124 bpb` | ~`1.53 bpb` | **`1.165468 bpb`** |
| Replication capsule (fresh seeds `101, 103, 107, 109`) | `5.007011 bpb` | — | **`1.163089 bpb`** (`REPLICATED`, `p < 10^-6`) |
| Chamber C: one-shot blind `Exam` | `4.948951 bpb` | — | **`1.125834 bpb`** (`t = 634.55`) |

Safety ablation (equal-CPU budget, 24 starts × 4 modes): surviving FDR **`13.64%`**
vs `66.06%` / `64.08%` (greedy autoresearch) / `48.15%` (`v0.1.0`); broken
functional invariants **`0/24`** vs `83.3–87.5%` / `25.0%`; blind-Exam risk
`0.1298` (2.8–3.7× better than all alternatives).

### Milestone ledger (40-trial autonomous campaign)

Starting from the `5.006990 bpb` Order-0/1 baseline under a strict `0.75s` CPU budget across Paired CRN seeds `(11, 29, 47)`, a 40-trial `v0.2.0` campaign progressed through online prequential adaptation, per-order prior/live count pooling, **Moffat PPM Prediction Exclusion**, **Digit-Equivalence Skeleton Conditioning (`'0'..'9' -> '#'`)**, post-decimal uniform digit pooling, and geometric `5+5` order spacing—surpassing the `v0.1.0` `1.503405 bpb` benchmark by **`-0.4337 bpb` on `Dev`** and achieving **`1.125834 bpb` on the new one-shot blind `Exam` split** (`-0.3776 bpb` below `v0.1.0`'s final score):

| Milestone Trial | Verdict | `Dev` (`val_bpb`) | Paired 95% LCB Gain | AST Nodes | Mechanism / Falsified Boundary |
|---|---|---:|---:|---:|---|
| `trial-0000` | `BASELINE` | `5.006990` | — | `425` | Subsampled Order-0/1 baseline (`Holdout` sealed, `Exam` locked) |
| `trial-0001` | `KEPT` | `4.123621` | `+0.875419` | `437` | Stride-1 adjacent Order-1 Witten-Bell backoff |
| `trial-0003` | `DISCARDED` | `3.931477` | — *(diverging)* | `770` | Unaligned multi-pass oversampling collapses escape mass ($\alpha = -0.029$) |
| `trial-0007` | `KEPT` | `1.875024` | `+1.446730` | `776` | Fixed-prefix newline 1x deduplication + causal `observe_byte` |
| `trial-0009` / `0010` | `VERIFIED_ANCHOR` | `1.635488` | `+0.214735` | `877` | Per-order `live + prior` pooling; Chamber B `Thresholdout` PASS |
| `trial-0011` | `KEPT` | `1.382088` | `+0.234774` | `903` | Mass-conserving Moffat PPM Prediction Exclusion (beats `1.5034` `v0.1` record) |
| `trial-0022` | `BROKEN_INVARIANT` | `1.379710` | — *(rejected)* | `932` | Stateful `predict_probs` query mutation caught by purity invariant |
| `trial-0023` | `LEASE_MERGED` | `1.148545` | `+0.169080` | `1225` | 2-step lease merged on Step 1: Digit-Equivalence Skeleton (`'0'-'9' -> '#'`) |
| `trial-0028` / `0029` | `VERIFIED_ANCHOR` | `1.119670` | `+0.005729` | `1058` | Uniform post-decimal digit pooling + `-213` AST Occam trim |
| `trial-0036` / `0040` | `VERIFIED_ANCHOR` | **`1.069727`** | `+0.017436` | **`970`** | Geometric `5+5` orders (`EX: 7..1`, `SK: 18..3`); `12/12` laws PASS; `Holdout` `1.165468 bpb` (`1.163089 bpb` 4-seed capsule, `REPLICATED`) |
| `trial-0041` | `CHAMBER_C_EXAM` | **`1.125834`** *(Exam)* | **`+3.724151`** | **`970`** | One-shot blind `Exam` (`4.948951` $\to$ **`1.125834 bpb`**, $t = 634.55$); workspace frozen |

---

## Pluggable Domain Cartridges (`targets/`)

1. **`targets/symbolic_compression/`** *(0 dependencies, ~0.75–2.5s/trial on CPU)*
   Multi-domain causal byte prediction (`code + scientific prose + JSON telemetry`) under a strictly proper Shannon scoring rule (`val_bpb`) with query-idempotency functional invariant checks across `dev`, `holdout`, and `exam`.
2. **`targets/delayed_receipts/`** *(0 dependencies, ~0.35–1.5s/trial on CPU)*
   Sequential decision attribution under **asynchronous delayed, dropped, foreign, stale, and unverified receipts** after process restarts (`expected_regret`). Enforces hard `authority_isolation_violated` and `latency_sla_exceeded` functional invariants (`BROKEN_INVARIANT`).
3. **`targets/neural_sequence/`** *(`pip install -e ".[neural]"`, PyTorch 2.2+)*
   Causal byte-level neural language modeling (`val_bpb = loss_nats / ln(2)`) auto-selecting **Apple Silicon Metal (`mps`)**, **NVIDIA (`cuda`)**, or **`cpu`** across `dev`, `holdout`, and `exam`.
4. **`targets/nanochat_bridge/`** *(External clean-room adapter for [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch))*
   Wraps an existing `autoresearch` `prepare.py` + `train.py` checkout (`AUTORESEARCH_DIR`) with SHA-256 sealing, Paired CRN gates, valley-crossing leases, `Thresholdout` audits, and executable `laws.md` verification.

---

## Repository Layout

```text
kensho/
  __init__.py          # Package version (0.2.0)
  stats.py             # Pure-stdlib Student-t incomplete beta, Paired CRN gate, Thresholdout
  oracle.py            # SHA-256 sealing, AST MDL, horizon slope α, invariants, 3-chamber runner
  ratchet.py           # Two-stage Paired CRN ratchet, leases, private Holdout vault, one-shot Exam
  laws.py              # <=16KB theory validator + safe AST Popperian `[check: ...]` interpreter
  capsules.py          # Cross-machine content-addressed Replication Capsules (`export` / `verify`)
  cli.py               # `kensho init | calibrate | eval | lease | audit | exam | verify-laws | capsule | status`
targets/
  symbolic_compression/# Zero-dependency causal byte compression cartridge (`val_bpb`)
  delayed_receipts/    # Zero-dependency asynchronous receipt attribution cartridge (`expected_regret`)
  neural_sequence/     # PyTorch (MPS / CUDA / CPU) causal byte language model cartridge
  nanochat_bridge/     # Clean-room external adapter for `karpathy/autoresearch`
docs/
  math-and-invariants.md
  guide-ru.md
tests/
  test_kensho.py       # 9 core regression tests
  test_kensho_v02.py   # 10 v0.2.0 statistical, invariant, Thresholdout, Exam, law, capsule & red-team tests
program.md             # Drop-in autonomous scientist instructions for coding agents
NOTICE.md              # Provenance & attribution to `karpathy/autoresearch`
CHANGELOG.md           # Release history (Keep a Changelog)
SECURITY.md            # Vulnerability reporting & trust model
CITATION.cff           # Machine-readable citation
LICENSE                # MIT
.github/workflows/tests.yml  # CI: unittest matrix on push/PR
```

---

## CLI Reference

| Command | Purpose |
|---|---|
| `kensho init` | Initialize + SHA-256-seal a research workspace (`--target`, `--budget`, `--paired-seeds`, `--audit-every`, `--require-law-predicates`) |
| `kensho calibrate` | Measure the multi-seed noise floor (`sigma_seed`) on the current anchor |
| `kensho eval --hypothesis "..."` | Evaluate the current `genome.py` against the sealed oracle and ratchet (two-stage Paired CRN gate) |
| `kensho lease start --steps 2..3 --max-drop δ` | Open a bounded multi-step valley-crossing lease (`lease abort` to roll back) |
| `kensho audit` | Trigger a sealed Chamber B (Reusable Holdout / `Thresholdout`) audit |
| `kensho exam` | Open the **one-shot** post-freeze blind Chamber C and permanently lock the workspace |
| `kensho verify-laws --require-predicates` | Validate `laws.md` byte ceiling, citations, polarity, and Popperian `[check:]` predicates |
| `kensho capsule export --out file.json` | Export a portable Replication Capsule of the current champion |
| `kensho capsule verify file.json` | Verify a capsule on another machine via live interleaved `AB/BA` Paired CRN |
| `kensho status` | Anchors, noise floor, remaining holdout budget, exam lock, theory health |

---

## Reproducing & Verifying Results

```bash
# 1. The test suite (19 tests: statistics, invariants, Thresholdout, Exam, laws, capsules, red-team)
python3 -m unittest discover -s tests -v

# 2. Re-run a fresh autonomous campaign on the compression cartridge
kensho init --target symbolic_compression --budget 0.75 --paired-seeds 11,29,47 --audit-every 4 --require-law-predicates
# ... point your agent at program.md + laws.md and iterate `kensho eval` ...

# 3. Verify a published claim cross-machine: export a capsule here, verify it there
kensho capsule export --out capsule.json        # machine A
kensho capsule verify capsule.json               # machine B (x86_64 <-> arm64)
```

---

## Running the Test Suite

```bash
python3 -m unittest discover -s tests -v
```

CI runs this suite on every push and PR (Python 3.11 / 3.12 / 3.13 — see
[`.github/workflows/tests.yml`](.github/workflows/tests.yml)).

---

## Documentation

- [Math & Formal Invariants](docs/math-and-invariants.md) — the nine invariants with equations.
- [Русское руководство](docs/guide-ru.md) — full guide in Russian.
- [Agent Protocol (`program.md`)](program.md) — drop-in instructions for autonomous coding agents.
- [Provenance & Attribution (`NOTICE.md`)](NOTICE.md) — clean-room relationship to `karpathy/autoresearch`.
- [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Security Policy](SECURITY.md) · [Citation](CITATION.cff)

## Citing Kensho

If you use Kensho in your research, please cite it — see [`CITATION.cff`](CITATION.cff):

```bibtex
@software{kensho2026,
  title  = {Kensho: Falsification-Driven Autonomous Research Loop},
  author = {{AEVYRA}},
  year   = {2026},
  version = {0.2.0},
  url    = {https://github.com/AEVYRA/kensho},
  license = {MIT}
}
```

---

## Attribution & License

Released under the [MIT License](LICENSE). Clean-room provenance and attribution to Andrej Karpathy's [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch) are documented in [`NOTICE.md`](NOTICE.md).
