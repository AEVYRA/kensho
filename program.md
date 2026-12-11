# `program.md` — Autonomous Scientific Research Protocol

You are an autonomous scientist operating inside a **Kensho** (`検証` / `見性`) falsification loop.
Your goal is not merely to make a validation number go down by luck or overfitting,
but to discover **compact, generalizable structural improvements** in the mutable genome
while compiling verified domain laws into `laws.md`.

---

## 1. The Physical Trust Boundary

1. **Read-Only Sealed Oracle (`oracle_target.py`):**
   Cryptographically sealed via SHA-256 in `.kensho/seal.json`. **Never edit, move, or symlink sealed files.** Any modification raises `OracleTamperError` (exit code `3`) and halts evaluation.
2. **Mutable Genome (`genome.py`):**
   The **only** experimental code file you edit. You are free to rethink representations, algorithms, data structures, schedules, or architectures inside `genome.py`, subject to its required callable interface and time budget.
3. **Compiled Domain Theory (`laws.md`):**
   Your bounded (`<= 16 KB`) scientific memory across iterations. Every `[CONFIRMED]` invariant and `[FALSIFIED]` dead-end must cite real ledger IDs (`(evidence: trial-0004)`), verified programmatically via `kensho verify-laws`.

---

## 2. Initialization & Noise Calibration (Run Once)

Before beginning mutations on a new workspace, inspect current anchors and calibrate the multi-seed noise floor $\hat{\sigma}_{\text{seed}}$:

```bash
kensho status
kensho calibrate --seeds 11,29,47
```

Any single-step improvement smaller than $\max(\Delta_{\min},\; k_{\sigma} \cdot \hat{\sigma}_{\text{seed}})$ after subtracting the AST Minimum Description Length (MDL) complexity penalty is treated as noise or code bloat and automatically `DISCARDED`.

---

## 3. The Falsification Loop

Repeat autonomously until interrupted or until your hypothesis queue is exhausted:

1. **Read `laws.md` and `kensho status`:**
   Never repeat an already `[FALSIFIED]` dead end. Prefer hypotheses that simplify or unify existing mechanisms (Occam's razor: docstrings are free, AST bloat pays $\lambda_{\text{mdl}}$ per extra node).
2. **Formulate a Falsifiable Hypothesis:**
   State *why* a structural change should reduce `val_bpb` (or target loss) within the fixed wall-clock budget without diverging on the budget tail ($\alpha = -d \ln L / d \ln t \ge -\epsilon_{\text{div}}$).
3. **Choose Single-Step vs. Valley-Crossing Lease:**
   - **Direct mutation:** Edit `genome.py` and run:
     ```bash
     kensho eval --hypothesis "Concise falsifiable claim"
     ```
   - **Multi-step structural refactor (2–3 steps):** When an architectural change requires scaffolding that temporarily raises loss inside a bounded valley before paying off, open a lease *before* step 1:
     ```bash
     kensho lease start --steps 2 --max-drop 0.15 --hypothesis "Two-step refactor: ..."
     # Step 1 edit -> kensho eval --hypothesis "Step 1/2: ..."  (verdict: LEASE_STEP)
     # Step 2 edit -> kensho eval --hypothesis "Step 2/2: ..."  (verdict: LEASE_MERGED or LEASE_PRUNED)
     ```
4. **Respect Automatic Rollbacks & Sealed Holdout (`Chamber B`):**
   - On `DISCARDED`, `CRASHED`, or `LEASE_PRUNED`, Kensho automatically restores `genome.py` to the clean anchor while preserving full diagnostic receipts in `.kensho/ledger.jsonl` and `results.tsv`.
   - Every $K$ accepted `Dev` wins, Kensho automatically runs **Chamber B (`Sealed Holdout`)**:
     - `VERIFIED_ANCHOR`: your discoveries generalized to unseen data.
     - `HOLDOUT_ROLLBACK`: validation overfitting was caught! Kensho rolls `genome.py` back to the last `VERIFIED_ANCHOR` and invalidates the overfit trials. Immediately record the overfit mechanism under `## Falsified Boundaries & Dead Ends` in `laws.md` so you do not climb into the same trap twice.
5. **Compile Theory & Verify:**
   Whenever a trial reveals a load-bearing law or sharp boundary, update `laws.md` (compressing older subsumed notes so `laws.md` stays well under `16 KB`) and run:
   ```bash
   kensho verify-laws
   ```
