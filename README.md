# Kensho (`検証` / `見性`)

**Falsification-Driven Autonomous Research Loop — Two-Chamber Holdout Protection, Valley-Crossing Leases, MDL Complexity Gate, and Compiled Domain Laws.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Core Dependencies: 0](https://img.shields.io/badge/Core_Dependencies-0_(stdlib)-2ea44f.svg)](pyproject.toml)

> *`検証` (kenshō) — experimental verification and falsification.*
> *`見性` (kenshō) — seeing directly into the underlying structure rather than surface noise.*

**[Русское руководство (`docs/guide-ru.md`)](docs/guide-ru.md)** · **[Math & Formal Invariants (`docs/math-and-invariants.md`)](docs/math-and-invariants.md)** · **[Agent Protocol (`program.md`)](program.md)**

---

## Why Kensho Exists

Andrej Karpathy's [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch) demonstrated a remarkably clean pattern for autonomous AI science: freeze the evaluation harness, give a coding agent a single mutable file under a fixed wall-clock budget, program the research loop in `program.md`, and ratchet forward whenever `val_bpb` improves.

Run that greedy single-split loop across **100+ overnight mutations**, however, and five structural failure modes emerge:

| Failure Mode in Greedy Single-Split Ratchets | How **Kensho** Solves It |
|---|---|
| **1. Validation Overfitting (Goodhart's Law):** Adaptive hill-climbing on a single `val` split inevitably fits split noise after dozens of queries. | **Two-Chamber Sealed Oracle (`Dev` + `Sealed Holdout`):** Agents iterate on Chamber A (`Dev`). Every $K$ accepted wins, Kensho automatically audits Chamber B (`Sealed Holdout`, whose scalar value is redacted from `kensho status`) and triggers **`HOLDOUT_ROLLBACK`** to the last `VERIFIED_ANCHOR` if generalization regresses. |
| **2. Local-Optima Trapping (`git reset --hard`):** Multi-step architectural changes often traverse a shallow loss saddle before paying off; a 1-step greedy ratchet kills step 1 immediately. | **Valley-Crossing Leases (`kensho lease start --steps 2..3`):** Bounded multi-step credit within a tolerated loss corridor $\delta_{\text{valley}}$. Merges (`LEASE_MERGED`) if step $S$ beats the pre-valley origin; rolls back cleanly (`LEASE_PRUNED`) otherwise. |
| **3. Seed Noise & Complexity Creep:** A `-0.0008 bpb` lucky seed fluctuation paid for by `+200` lines of brittle heuristics permanently pollutes the codebase. | **Noise Calibration + AST MDL Gate:** `kensho calibrate` measures $\hat{\sigma}_{\text{seed}}$ across seeds, while docstring-exempt AST node growth pays an explicit Minimum Description Length penalty $\lambda_{\text{mdl}} \cdot \max(0, \Delta\text{AST})$. |
| **4. Short-Horizon Myopia ("Sprinters"):** Fixed short budgets reward aggressive schedules that drop fast early and diverge on the tail. | **Horizon Scaling Slope ($\alpha = -d \ln L / d \ln t$):** Log-log tail regression automatically discards diverging trajectories (`diverging_tail = true`). |
| **5. Forgotten Dead Ends & Context Rot:** `git reset --hard` erases negative knowledge, or raw experiment logs bloat agent context. | **Evidence-Linked Theory (`laws.md`, `<= 16 KB`):** Compact compiled domain memory where every `[CONFIRMED]` law and `[FALSIFIED]` boundary is programmatically checked against real `.kensho/ledger.jsonl` trial receipts (`kensho verify-laws`). |

---

## Architecture

```text
                       ┌──────────────────────────────────────┐
                       │   program.md  (Research Protocol)    │
                       │   laws.md     (<=16KB Domain Theory) │
                       └──────────────────┬───────────────────┘
                                          │ reads & updates
                                          ▼
                       ┌──────────────────────────────────────┐
                       │         Autonomous Agent             │
                       │    edits ONLY mutable `genome.py`    │
                       └──────────────────┬───────────────────┘
                                          │ `kensho eval --hypothesis "..."`
                                          ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                     Kensho Falsification Ratchet (`kensho/`)                    │
│                                                                                 │
│  1. SHA-256 Trust Check ──► `seal.json` verifies `oracle_target.py` untouched   │
│  2. Chamber A (`dev`)   ──► fixed wall-clock run (`python3 -B`, causal scoring) │
│  3. Popperian Gate      ──► L_eff = L_dev + λ_mdl·ΔAST, gain >= max(Δ_min, k·σ) │
│                             + Horizon Slope α >= -ε_div (or active Lease step)  │
│  4. Every K Dev Wins    ──► Chamber B (`holdout`) Audit:                        │
│                               • generalizes ──► promote `VERIFIED_ANCHOR`       │
│                               • overfits    ──► `HOLDOUT_ROLLBACK` + invalidate │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## 60-Second Quickstart (Zero Dependencies, Runs on Any Laptop)

Kensho's core engine (`kensho/`) uses **zero third-party dependencies** (Python 3.11+ standard library only) and ships with `symbolic_compression`, a cheat-proof causal byte-level compression benchmark (`val_bpb`) that runs in `~1–2s` per trial on CPU:

```bash
git clone https://github.com/AEVYRA/kensho.git
cd kensho
pip install -e .

# 1. Initialize workspace and cryptographically seal the oracle (SHA-256)
kensho init --target symbolic_compression --budget 1.5 --audit-every 3

# 2. Measure multi-seed noise floor sigma_seed
kensho calibrate --seeds 11,29,47

# 3. Inspect anchors, noise threshold, and theory status
kensho status
```

Now point your coding agent (Claude Code, Codex, Gemini CLI, Cursor, etc.) at [`program.md`](program.md):

> *"Read `program.md` and `kensho status`. Run falsification-driven experiments on `workspace/symbolic_compression/genome.py` to minimize `val_bpb`, use valley-crossing leases when refactoring data structures, and compile verified findings into `laws.md`."*

---

## Real Empirical Trajectory (`symbolic_compression`, `0.75s` Silicon Budget)

Below is an actual 6-step trajectory recorded on `symbolic_compression` (`calibrate` measured $\hat{\sigma}_{\text{seed}} = 0.000160\text{ bpb}$ across seeds `11, 29, 47`), demonstrating greedy wins, an automatically rolled-back falsification, a **2-step Valley-Crossing Lease**, and an automatic **Sealed Holdout (`Chamber B`)** promotion reducing `val_bpb` from **`5.006863`** down to **`1.503405 bpb`**:

```tsv
trial_id    verdict          dev_loss  eff_loss  anchor_loss  horizon_slope  ast_nodes  hypothesis
trial-0000  BASELINE         5.006863  5.006863  5.006863      0.00016       425        Initial baseline anchor (sealed dev + holdout)
trial-0001  KEPT             4.044122  4.044122  5.006863     -0.00223       425        Contiguous Order-1 transitions with Witten-Bell unique-continuation escape
trial-0002  KEPT             2.957608  2.957608  4.044122      0.00202       421        Interpolate multi-order suffix counts across orders 0..3
trial-0003  DISCARDED        3.457336  3.464836  2.957608      0.00288       471        Heavy static absolute discounting (0.65..0.90) without causal stream adaptation
trial-0004  LEASE_STEP       2.993410  3.002560  2.957608      0.00496       482        Lease step 1/2: scaffold dual static+live Order-4 tables (reserved prior mass)
trial-0005  LEASE_MERGED     1.503405  1.549155  2.957608      0.00153       726        Lease step 2/2: wire causal post-scoring observe_byte cache + recursive discounting
trial-0006  VERIFIED_ANCHOR  1.503405  1.503405  5.006863      0.00267       726        Sealed Holdout audit of trial-0001, trial-0002, trial-0005
```

Notice two crucial dynamics in the ledger above:
1. **`trial-0004` (`LEASE_STEP`)** temporarily degraded effective loss from `2.957608` to `3.002560` (`+0.044952 <= 0.250000` valley corridor) while introducing dual static + live tables. A greedy ratchet would have destroyed it immediately with `git reset --hard`; Kensho kept the lease alive, enabling **`trial-0005` (`LEASE_MERGED`)** to cross the saddle down to **`1.503405 bpb`**.
2. Resulting **`laws.md`** passes `kensho verify-laws` (`935 / 16384 bytes`, `ok: true`):
   ```markdown
   ## Confirmed Invariants
   - [CONFIRMED] L-01: Contiguous Order-1 transitions with Witten-Bell escape mass cut val_bpb by ~0.95 bpb over subsampled fixed-weight bigrams (evidence: trial-0001)
   - [CONFIRMED] L-02: Multi-order suffix interpolation across orders 0..3 yields an additional >1.09 bpb gain without tail divergence (evidence: trial-0002)
   - [CONFIRMED] L-03: Two-step valley crossing into Order-4 recursive discounting paired with causal post-scoring stream adaptation drops val_bpb to ~1.50 bpb and generalizes on Sealed Holdout (evidence: trial-0005, trial-0006)

   ## Falsified Boundaries & Dead Ends
   - [FALSIFIED] F-01: Heavy static absolute discounting (0.65..0.90) without causal stream adaptation over-penalizes rare static contexts and regresses val_bpb by +0.53 bpb (evidence: trial-0003)
   ```

---

## Pluggable Domain Cartridges (`targets/`)

Kensho decouples the **scientific ratchet** from the **experimental substrate**:

1. **`targets/symbolic_compression/`** *(0 dependencies, ~1–3s/trial on CPU)*
   Multi-domain causal byte prediction (`code + scientific prose + JSON telemetry`). Uses a **strictly proper Shannon scoring rule** inside the sealed oracle: at byte $i$, `genome.py` receives only a fresh 64-byte slice of causal past bytes `data[max(0, i-64):i]` and returns 256 non-negative weights; the oracle normalizes $\sum p = 1$ and scores $-\log_2 p(x_i)$ *before* calling `observe_byte(x_i)`, making metric reward-hacking mathematically impossible.
2. **`targets/neural_sequence/`** *(`pip install -e ".[neural]"`, PyTorch 2.2+)*
   Causal byte-level sequence modeling (`val_bpb = loss_nats / ln(2)`) that auto-selects **Apple Silicon Metal (`mps`)**, **NVIDIA (`cuda`)**, or **`cpu`**. Ideal for rapid architectural search on a Mac mini / MacBook (M1–M4) or single GPU (`~10–25s` budgets).
3. **`targets/nanochat_bridge/`** *(External adapter for [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch))*
   Clean-room bridge (zero vendored code) wrapping an existing `autoresearch` `prepare.py` + `train.py` checkout (`AUTORESEARCH_DIR`) with Kensho's SHA-256 sealing, valley-crossing leases, holdout audits, and `laws.md` verification. See [`targets/nanochat_bridge/README.md`](targets/nanochat_bridge/README.md).

---

## Repository Layout

```text
kensho/
  __init__.py          # Package version
  oracle.py            # SHA-256 sealing, docstring-exempt AST MDL, horizon slope α, chamber runner
  ratchet.py           # Falsification ratchet, valley-crossing leases, sealed holdout rollback
  laws.py              # <=16KB theory validator with ledger trial & polarity verification
  cli.py               # `kensho init | calibrate | eval | lease | audit | verify-laws | status`
targets/
  symbolic_compression/# Zero-dependency causal byte compression benchmark (`val_bpb`)
  neural_sequence/     # PyTorch (MPS / CUDA / CPU) causal byte language model cartridge
  nanochat_bridge/     # Clean-room external adapter for `karpathy/autoresearch`
docs/
  math-and-invariants.md
  guide-ru.md
tests/
  test_kensho.py       # 9 end-to-end invariant tests (tampering, MDL, α-divergence, leases, holdout rollback)
program.md             # Drop-in autonomous scientist instructions for coding agents
NOTICE.md              # Provenance & attribution to `karpathy/autoresearch`
LICENSE                # MIT
```

---

## Running the Test Suite

```bash
python3 -m unittest discover -s tests -v
```

---

## Attribution & License

Released under the [MIT License](LICENSE).
Conceptual lineage and clean-room attribution to Andrej Karpathy's [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch) are documented in [`NOTICE.md`](NOTICE.md).
