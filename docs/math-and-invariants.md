# Mathematical Model & Falsification Invariants

Kensho turns an autonomous code-mutation loop from a greedy single-split hill climber into a **falsification-driven Popperian ratchet**. Below are the six formal invariants enforced by `kensho/oracle.py`, `kensho/ratchet.py`, and `kensho/laws.py`.

---

## 1. Cryptographic Trust Boundary (`kensho-seal/v1`)

Let $\mathcal{O} = \{o_1, \dots, o_m\}$ be the read-only oracle files and $g_t$ be the mutable genome at trial $t$. At `kensho init`, Kensho records:

$$S_0(o_j) = \operatorname{SHA256}(o_j) \quad \forall o_j \in \mathcal{O}$$

Before every `calibrate`, `eval`, `lease`, `audit`, or `status` operation, Kensho verifies that no $o_j$ is missing, symlinked, or altered ($S_t(o_j) = S_0(o_j)$). Any mismatch raises `OracleTamperError` fail-closed (`rc = 3`). Furthermore, child evaluations execute with `python3 -B` (`PYTHONDONTWRITEBYTECODE=1`) to eliminate same-size sub-second `.pyc` cache collisions during rapid autonomous edits.

---

## 2. Noise-Calibrated Minimum Description Length (MDL) Objective

Raw validation improvements on stochastic training budgets conflate genuine structural signal with seed variance and code bloat.

1. **Multi-Seed Noise Floor ($\hat{\sigma}_{\text{seed}}$):** `kensho calibrate` evaluates the anchor genome across $M \ge 2$ distinct seeds $\{s_1, \dots, s_M\}$ on Chamber A (`Dev`) under fixed wall-clock budget $B$, computing sample standard deviation $\hat{\sigma}_{\text{seed}}$.
2. **Docstring-Exempt AST Complexity ($C(g_t)$):** Let $\operatorname{AST}(g_t)$ be the total Python AST node count of `genome.py` minus module/class/function docstring literal nodes (so documenting scientific insights carries zero penalty).
3. **Effective Loss & Acceptance Gate:** Relative to reference anchor $g^\star$ with loss $L_{\text{dev}}(g^\star)$ and complexity $C(g^\star)$, candidate $g_t$ has effective loss:

$$L_{\text{eff}}(g_t) = L_{\text{dev}}(g_t) + \lambda_{\text{mdl}} \cdot \max\!\big(0,\; C(g_t) - C(g^\star)\big)$$

Candidate $g_t$ is accepted (`KEPT` or `LEASE_MERGED`) only if:

$$L_{\text{dev}}(g^\star) - L_{\text{eff}}(g_t) \;\ge\; \max\!\big(\Delta_{\min},\; k_\sigma \cdot \hat{\sigma}_{\text{seed}}\big)$$

---

## 3. Horizon Scaling Slope ($\alpha$)

Fixed wall-clock budgets (e.g., 5 minutes on a single GPU or 2 seconds on CPU) naturally bias greedy selection toward **short-horizon sprinters**: aggressive learning rates or tiny capacity models that drop loss quickly in the first 30% of the budget and then plateau or diverge.

During each run, the oracle emits intermediate trajectory points $\{(t_i, L_i)\}_{i=1}^n$. Over the budget tail $t_i \ge \tau_{\text{tail}} \cdot t_n$ (default $\tau_{\text{tail}} = 0.35$), Kensho fits the power-law exponent via log-log ordinary least squares:

$$\alpha \;=\; -\frac{\operatorname{Cov}(\ln t,\; \ln L)}{\operatorname{Var}(\ln t)} \;\approx\; -\frac{d \ln L}{d \ln t}$$

- $\alpha > 0$: loss continues to decay across the tail of the compute budget.
- $\alpha < -\epsilon_{\text{div}}$ (default $\epsilon_{\text{div}} = 0.015$): the trajectory is actively diverging or overfitting late in the budget window (`diverging_tail = true`), and Kensho rejects the mutation even if its final point beat a weak baseline.

---

## 4. Bounded Valley-Crossing Leases

Greedy `git reset --hard` ratchets trap agents in local optima whenever an architectural transition $g^\star \to g_{t+1} \to g_{t+2}$ must cross a shallow loss saddle (for example, introducing a new representation before calibrating its discounting or schedule).

A lease $\mathcal{L}(H, S_{\max}, \delta_{\text{valley}})$ freezes pre-valley snapshot $g_{\text{origin}} = g^\star$ for $2 \le S_{\max} \le 3$ steps:

- **Merge (`LEASE_MERGED`):** If at step $s \le S_{\max}$ candidate $g_t$ beats $g_{\text{origin}}$ by the MDL + noise threshold with a non-diverging tail, the valley is crossed and $g^\star \leftarrow g_t$.
- **Continue (`LEASE_STEP`):** Otherwise, if $s < S_{\max}$ and $L_{\text{eff}}(g_t) - L_{\text{dev}}(g_{\text{origin}}) \le \delta_{\text{valley}}$, $g_t$ remains on disk for the next refinement step.
- **Prune (`LEASE_PRUNED`):** If the valley corridor $\delta_{\text{valley}}$ is breached or step $S_{\max}$ finishes below threshold, `genome.py` rolls back atomically to $g_{\text{origin}}$ while preserving all intermediate receipts in `.kensho/ledger.jsonl`.

---

## 5. Two-Chamber Sealed Holdout (`Chamber A` vs. `Chamber B`)

When an autonomous agent executes 100+ sequential mutations against a single validation split, adaptive data analysis guarantees eventual validation overfitting (Goodhart's Law).

Kensho separates evaluation into two disjoint chambers:

- **Chamber A (`dev`):** Queried on every `kensho eval` to drive fast hypothesis iteration.
- **Chamber B (`holdout`):** Never queried during normal steps, and its exact scalar value is redacted from `kensho status`. Every $K$ accepted `dev` wins (`--audit-every K`), Kensho automatically runs Chamber B against the last verified checkpoint $g_{\text{verified}}$:
  - If $L_{\text{holdout}}(g^\star) \le L_{\text{holdout}}(g_{\text{verified}}) + \max(\tau_{\text{holdout}}, k_\sigma \hat{\sigma}_{\text{seed}})$, Kensho promotes $g_{\text{verified}} \leftarrow g^\star$ (`VERIFIED_ANCHOR`).
  - Otherwise, Kensho triggers **`HOLDOUT_ROLLBACK`**, restoring `genome.py` and `dev_anchor` to $g_{\text{verified}}$ and marking the intervening pending `dev` trials as `invalidated_trials`.

---

## 6. Evidence-Linked Domain Theory (`laws.md`)

To prevent both memory loss across sessions and unbounded prompt bloat ("context rot"), `laws.md` enforces two programmatic constraints (`kensho verify-laws`):

1. **Hard Information Ceiling:** `len(laws.md.encode("utf-8")) <= 16,384` bytes, forcing the agent to synthesize general laws rather than appending raw logs.
2. **Ledger Citation & Polarity Verification:**
   - Every `- [CONFIRMED] <ID>: ... (evidence: trial-XXXX)` must cite existing accepted trials (`BASELINE`, `KEPT`, `LEASE_MERGED`, `VERIFIED_ANCHOR`) and **must not** cite any trial invalidated by a subsequent `HOLDOUT_ROLLBACK`.
   - Every `- [FALSIFIED] <ID>: ... (evidence: trial-YYYY)` must cite at least one rejected or rolled-back receipt (`DISCARDED`, `LEASE_PRUNED`, `HOLDOUT_ROLLBACK`, `CRASHED`).
