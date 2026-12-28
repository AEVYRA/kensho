# Mathematical Model & Falsification Invariants (`v0.2.0`)

Kensho transforms an autonomous code-mutation loop from a greedy single-split hill climber into a **falsification-driven Popperian ratchet**. Below are the nine formal invariants enforced by `kensho/oracle.py`, `kensho/stats.py`, `kensho/ratchet.py`, `kensho/laws.py`, and `kensho/capsules.py`.

---

## 1. Cryptographic Trust Boundary (`kensho-seal/v1`)

Let $\mathcal{O} = \{o_1, \dots, o_m\}$ be the read-only oracle and functional-check scripts, and let $g_t$ be the mutable genome at trial $t$. At `kensho init`, Kensho records:

$$S_0(o_j) = \operatorname{SHA256}(o_j) \quad \forall o_j \in \mathcal{O}$$

Before every `calibrate`, `eval`, `lease`, `audit`, `exam`, `capsule`, or `status` operation, Kensho verifies that no $o_j$ is missing, replaced by a symlink, or modified ($S_t(o_j) = S_0(o_j)$). Any mismatch raises `OracleTamperError` fail-closed (`rc = 3`). Child processes execute under `python3 -B` (`PYTHONDONTWRITEBYTECODE=1`) to prevent same-size sub-second `.pyc` cache collisions during rapid autonomous mutations.

---

## 2. Explicit Separation of Functional Invariants (`BROKEN_INVARIANT` vs. `DISCARDED` vs. `CRASHED`)

Autonomous optimizers frequently discover degenerate shortcuts that lower a scalar loss by violating task contracts (e.g., mutating hidden state during read-only probes, accepting unauthorized/foreign credentials, or exceeding latency SLAs).

Kensho separates failure modes into three orthogonal ledger categories:

1. **`CRASHED`:** Syntax error, runtime exception, non-finite metric, or wall-clock timeout.
2. **`BROKEN_INVARIANT`:** The genome ran to completion and produced a finite loss $L_{\text{dev}}(g_t)$, but violated one or more oracle-reported `"invariants"` or external sealed `--checks` assertions (`invariants_ok = false`, `failed_invariants = [...]`). Even if $L_{\text{dev}}(g_t) \ll L_{\text{dev}}(g^\star)$, Kensho immediately rejects and rolls back $g_t$.
3. **`DISCARDED`:** All functional invariants hold (`invariants_ok = true`), but the candidate failed the statistical, MDL complexity, or horizon-slope selection gate.

---

## 3. Two-Stage Sequential Paired CRN Gate (`AB/BA` Common Random Numbers)

Unpaired multi-seed noise thresholds ($k_\sigma \hat{\sigma}_{\text{seed}}$) suffer from a fundamental statistical dilemma: when seed-to-seed difficulty variance $\operatorname{Var}[\eta(s)]$ is large, an unpaired threshold becomes overly conservative (high false-negative rate on genuine moderate improvements), whereas single-seed greedy selection suffers high false-discovery rate (Winner's Curse).

Under **Common Random Numbers (CRN)** across $M \ge 2$ paired seeds $\mathcal{S} = (s_1, \dots, s_M)$, write:

$$L(g, s_j) = \mu(g) + \eta(s_j) + \epsilon_{g,j}$$

Taking paired differences on each common seed $s_j$ cancels $\eta(s_j)$ identically:

$$d_j = L_{\text{dev}}(g^\star, s_j) - \Big(L_{\text{dev}}(g_t, s_j) + \lambda_{\text{mdl}} \cdot \max\!\big(0,\; C(g_t) - C(g^\star)\big)\Big)$$

To preserve high throughput under fixed compute budgets, Kensho executes a **two-stage sequential gate**:

1. **Stage 1 (Fast Screen):** Evaluate $g_t$ on primary seed $s_1$. Immediately abort on `CRASHED`, `BROKEN_INVARIANT`, diverging tail, or clear single-seed regression $d_1 < -\max(\Delta_{\min}, 1.5\hat{\sigma}_{\text{screen}})$, where $\hat{\sigma}_{\text{paired}} = \operatorname{stdev}(d_j)$ is **anchor-bound**: it is measured by the Stage-2 gate that created the current anchor (a kept candidate) and is restored with the anchor on lease abort/prune and Holdout rollback, so a discarded candidate — in particular one heterogeneous outlier — can never move the thresholds later steps are judged by. Before the first kept gate it falls back to the level statistic $\hat{\sigma}_{\text{seed}}$ (seed difficulty $\eta(s)$ must not set noise thresholds once paired differences are measured). The screen is a **throughput heuristic, not an equivalent statistical decision**: it judges one seed, so it can false-discard a candidate the full Stage-2 gate would have passed; that cost is accepted in exchange for saved Stage-2 compute, and only Stage 2 decides acceptance. One degenerate case is handled explicitly: $\hat{\sigma}_{\text{paired}} = 0$ exactly (a deterministic cartridge after a uniform kept step) cannot distinguish true zero paired noise from heterogeneity not yet measured, and using it as the screen sigma would be an absorbing state — heterogeneous candidates would be discarded on $s_1$ before Stage 2 could ever re-measure $\hat{\sigma}_{\text{paired}}$. Hence $\hat{\sigma}_{\text{screen}} = \hat{\sigma}_{\text{seed}}$ when $\hat{\sigma}_{\text{paired}} = 0$, while the single-seed win threshold keeps $\hat{\sigma}_{\text{paired}}$. $\hat{\sigma}_{\text{paired}}$ is a Dev statistic only — the Chamber B Holdout audit's legacy fallback tolerance (used when no paired Holdout seed map exists) still scales with $\hat{\sigma}_{\text{seed}}$, so a discarded Dev candidate cannot change that fallback tolerance for an unchanged pending anchor, and $\hat{\sigma}_{\text{paired}}$ is never used for Holdout acceptance. (A kept anchor does update $\hat{\sigma}_{\text{seed}}$, so the fallback may legitimately vary across accepted anchors.)
2. **Stage 2 (Balanced `AB/BA` Paired CRN):** Promising candidates are evaluated contemporaneously alongside reference anchor $g^\star$ across all $s_j \in \mathcal{S}$ using alternating `BA` / `AB` execution order (canceling linear CPU thermal/clock drift under wall-clock budgets). Using exact pure-Python regularized incomplete beta quantiles $t_{1-\alpha, M-1}$ (`kensho/stats.py`), candidate $g_t$ is accepted iff:

$$\bar{d} \ge \Delta_{\min}, \qquad \operatorname{LCB}_{1-\alpha}(d) = \bar{d} - t_{1-\alpha, M-1}\frac{s_d}{\sqrt{M}} \ge 0, \qquad \frac{1}{M}\sum_{j=1}^M \mathbb{I}[d_j > 0] \ge \pi_{\min}$$

---

## 4. Docstring-Exempt Minimum Description Length (MDL)

Let $C(g_t)$ be the Python AST node count of `genome.py` excluding module, class, and function docstring literals (so documenting scientific hypotheses carries zero penalty). Every extra AST node above the reference anchor pays $\lambda_{\text{mdl}}$, ensuring micro-gains bought via brittle code bloat yield $d_j < 0$ and are automatically discarded.

---

## 5. Horizon Scaling Slope ($\alpha$)

Over the tail $t_i \ge 0.35 \, t_n$ of each trial's wall-clock budget, Kensho estimates the power-law decay exponent:

$$\alpha \;=\; -\frac{\operatorname{Cov}(\ln t,\; \ln L)}{\operatorname{Var}(\ln t)} \;\approx\; -\frac{d \ln L}{d \ln t}$$

Trajectories with $\alpha < -\epsilon_{\text{div}}$ (default $\epsilon_{\text{div}} = 0.015$) are flagged `diverging_tail = true` and rejected.

---

## 6. Bounded Valley-Crossing Leases

A lease $\mathcal{L}(H, S_{\max}, \delta_{\text{valley}})$ freezes pre-valley snapshot $g_{\text{origin}} = g^\star$ for $2 \le S_{\max} \le 3$ steps:

- **`LEASE_MERGED`:** Candidate crosses the saddle and passes the Paired CRN + MDL gate relative to $g_{\text{origin}}$.
- **`LEASE_STEP`:** Intermediate step remains within valley corridor $L_{\text{eff}}(g_t) - L_{\text{dev}}(g_{\text{origin}}) \le \delta_{\text{valley}}$ with remaining steps $> 0$.
- **`LEASE_PRUNED`:** Corridor breached or steps exhausted without beating $g_{\text{origin}}$; `genome.py` rolls back atomically to $g_{\text{origin}}$ while preserving all ledger receipts.

---

## 7. Three-Chamber Generalization Hierarchy: `Dev`, Reusable Holdout (`Thresholdout`), and One-Shot `Exam`

1. **Chamber A (`dev`):** Fast iterative falsification chamber.
2. **Chamber B (`holdout` — Private Reusable Holdout Vault):**
   - Exact continuous holdout scalars and a 256-bit HMAC key live exclusively inside `.kensho/holdout_vault.json` (`0600`) and are **never** written to `status()`, `state.json`, or `ledger.jsonl` (eliminating continuous float leakage).
   - Every $K$ accepted Dev wins, Chamber B checks:
     1. **Paired Holdout Regression Bound:** $L_{\text{hold}}(g^\star) \le L_{\text{hold}}(g_{\text{ver}}) + \tau_H$, where $\tau_H = \max(\tau_{\text{holdout}}, t_{1-\alpha, M-1}\operatorname{SE}_{\text{paired}, H})$ uses *paired* common-seed holdout standard error rather than unpaired cross-seed variance.
     2. **No-Creep Ceiling:** $L_{\text{hold}}(g^\star) \le \min_{u \le t} L_{\text{hold}}(g_{\text{ver}, u}) + \tau_H$, blocking cumulative $+0.4\tau_H$ ratchet drift across successive audits.
     3. **`Thresholdout` Generalization-Gap Guard (Dwork et al., 2015):** Compares Dev gain $\Delta_{\text{dev}}$ against Holdout gain $\Delta_{\text{hold}}$ using HMAC-keyed $\operatorname{Laplace}(0, 2\sigma_{\text{thr}})$ threshold jitter. Within-threshold audits deduct `1` query from `holdout_budget_remaining`; overfit breaches trigger **`HOLDOUT_ROLLBACK`** and deduct penalty cost `4`. Exhausting the budget raises `HoldoutBudgetExhaustedError`.
3. **Chamber C (`exam` — One-Shot Post-Freeze Ceremony):**
   `kensho exam` evaluates `baseline_anchor.py` (`trial-0000`) and `verified_anchor.py` via interleaved `AB/BA` Paired CRN on a third disjoint blind split (`--chamber exam`), writes `.kensho/exam_receipt.json`, and permanently locks the workspace (`ExamAlreadyOpenedError` on any subsequent `eval`, `audit`, `lease`, or second `exam`).

---

## 8. Executable Popperian Domain Laws (`laws.md`)

In addition to the `<= 16,384` byte ceiling and ledger citation/polarity/rollback checks, Kensho `v0.2.0` compiles executable predicates `[check: <expr>]`:

- Evaluated via a strict whitelist AST interpreter (`0` `eval()` / `exec()`, bounded AST depth, read-only `trial.*` and `baseline.*` views).
- **Empirical Adequacy:** `[check: <expr>]` must evaluate to `True` on the cited ledger trial(s).
- **Popperian Demarcation (Anti-Tautology):** `[check: <expr>]` is also evaluated across a diverse counterfactual boundary grid and **must evaluate to `False` on at least one counterfactual**, rejecting unfalsifiable tautologies such as `[check: 1 == 1]` or `[check: trial.dev_loss >= 0 or trial.dev_loss < 0]`.

---

## 9. Portable Replication Capsules (`kensho-replication-capsule/v2`)

`kensho capsule export` bundles canonical metadata, generic OS/CPU architecture descriptors (zero private hostnames or paths), sealed oracle SHA-256 digests, reference/parent/candidate genome sources, paired seeds, and cited Popperian laws into a content-addressed `sha256:...` JSON capsule. On any target machine (`x86_64 <-> arm64`), `kensho capsule verify` validates the capsule and oracle hashes, runs live interleaved `AB/BA` Paired CRN in an isolated temporary directory, re-executes all bundled `[check: ...]` law predicates on the replicated measurements, and emits a signed `sha256:...` Replication Receipt (`REPLICATED` | `EFFECT_VANISHED` | `INVARIANT_BROKEN` | `LAW_PREDICATE_FAILED`).
