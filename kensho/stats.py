"""Zero-dependency statistical primitives for Kensho v0.2.0.

Implements:
1. Exact Student's t cumulative distribution and quantiles via regularized
   incomplete beta continued fractions (pure Python stdlib, <1e-11 accuracy,
   with closed-form Cauchy/df=2 formulas and full NaN/overflow protection).
2. Paired Common-Random-Numbers (CRN) difference tests with one-sided lower
   confidence bounds (LCB) and sign-consistency checks.
3. Reusable Holdout (`Thresholdout`, Dwork et al., Science 2015) HMAC-keyed
   Laplace-jittered regression, no-creep ceiling, and generalization-gap checks.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import math
import statistics
from typing import Sequence


def _require_finite(name: str, value: float) -> float:
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for incomplete beta function I_x(a, b) (Lentz's method)."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Compute I_x(a, b) for 0 <= x <= 1, a > 0, b > 0."""
    fa = _require_finite("a", a)
    fb = _require_finite("b", b)
    fx = _require_finite("x", x)
    if fa <= 0.0 or fb <= 0.0:
        raise ValueError(f"Beta parameters must be positive, got a={a}, b={b}")
    if fx < 0.0 or fx > 1.0:
        raise ValueError(f"Beta argument x must lie in [0, 1], got {x}")
    if fx == 0.0:
        return 0.0
    if fx == 1.0:
        return 1.0
    lbeta = math.lgamma(fa) + math.lgamma(fb) - math.lgamma(fa + fb)
    bt = math.exp(fa * math.log(fx) + fb * math.log(1.0 - fx) - lbeta)
    if fx < (fa + 1.0) / (fa + fb + 2.0):
        return bt * _betacf(fa, fb, fx) / fa
    return 1.0 - bt * _betacf(fb, fa, 1.0 - fx) / fb


def student_t_cdf(t_val: float, df: int) -> float:
    """Exact cumulative distribution function P(T <= t_val) for Student's t(df)."""
    if df < 1:
        raise ValueError(f"Degrees of freedom must be >= 1, got {df}")
    ft = float(t_val)
    if math.isnan(ft):
        raise ValueError("t_val cannot be NaN")
    if not math.isfinite(ft):
        return 1.0 if ft > 0.0 else 0.0
    if ft == 0.0:
        return 0.5
    if abs(ft) > 1.0e150:
        return 1.0 if ft > 0.0 else 0.0
    v = float(df)
    x = v / (v + ft * ft)
    ib = regularized_incomplete_beta(0.5 * v, 0.5, x)
    if ft > 0.0:
        return 1.0 - 0.5 * ib
    return 0.5 * ib


def student_t_quantile(prob: float, df: int) -> float:
    """One-sided quantile t_{prob, df} via closed-form (df<=2) or bracketed bisection."""
    fp = _require_finite("prob", prob)
    if not (0.0 < fp < 1.0):
        raise ValueError(f"Quantile probability must lie in (0, 1), got {prob}")
    if df < 1:
        raise ValueError(f"Degrees of freedom must be >= 1, got {df}")
    if abs(fp - 0.5) < 1e-15:
        return 0.0
    if fp < 0.5:
        return -student_t_quantile(1.0 - fp, df)

    if df == 1:
        return math.tan(math.pi * (fp - 0.5))
    if df == 2:
        return (2.0 * fp - 1.0) / math.sqrt(2.0 * fp * (1.0 - fp))

    lo = 0.0
    hi = 2.0
    while student_t_cdf(hi, df) < fp:
        lo = hi
        hi *= 2.0
        if hi >= 1.0e140:
            break
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df) < fp:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12 * max(1.0, mid):
            break
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class PairedGateSummary:
    seeds: tuple[int, ...]
    anchor_losses: tuple[float, ...]
    candidate_losses: tuple[float, ...]
    mdl_penalty: float
    paired_gains: tuple[float, ...]
    mean_raw_gain: float
    mean_eff_gain: float
    std_paired_gain: float
    se_paired_gain: float
    t_stat: float
    p_value_one_sided: float
    lcb_eff_gain: float
    positive_fraction: float
    alpha: float
    passed: bool
    reason: str


def evaluate_paired_crn_gate(
    *,
    seeds: Sequence[int],
    anchor_losses: Sequence[float],
    candidate_losses: Sequence[float],
    mdl_penalty: float,
    min_improvement: float,
    alpha: float = 0.05,
    min_positive_fraction: float = 0.75,
    lcb_floor: float = 0.0,
) -> PairedGateSummary:
    """Evaluate candidate vs anchor using Paired Common Random Numbers (CRN).

    d_j = anchor_loss(s_j) - (candidate_loss(s_j) + mdl_penalty).
    Passes iff:
      1. mean(d_j) >= min_improvement (practical effect size),
      2. LCB_{1-alpha}(d) >= lcb_floor (statistical significance over paired noise, 0 < alpha < 0.5),
      3. fraction(d_j > 0) >= min_positive_fraction (robustness against single-seed outlier).
    """
    if len(seeds) != len(anchor_losses) or len(seeds) != len(candidate_losses):
        raise ValueError("Paired CRN arrays must have equal length")
    m = len(seeds)
    if m < 2:
        raise ValueError("Paired CRN gate requires at least 2 seeds")

    f_alpha = _require_finite("alpha", alpha)
    if not (0.0 < f_alpha < 0.5):
        raise ValueError(f"Significance level alpha must lie strictly in (0, 0.5), got {alpha}")
    f_mdl = _require_finite("mdl_penalty", mdl_penalty)
    f_min_imp = _require_finite("min_improvement", min_improvement)
    f_pos_min = _require_finite("min_positive_fraction", min_positive_fraction)
    f_lcb_floor = _require_finite("lcb_floor", lcb_floor)

    anc = [_require_finite(f"anchor_losses[{i}]", x) for i, x in enumerate(anchor_losses)]
    cand = [_require_finite(f"candidate_losses[{i}]", x) for i, x in enumerate(candidate_losses)]

    raw_gains = [a - c for a, c in zip(anc, cand)]
    eff_gains = [g - f_mdl for g in raw_gains]
    mean_raw = statistics.mean(raw_gains)
    mean_eff = statistics.mean(eff_gains)
    sd = statistics.stdev(eff_gains)
    se = sd / math.sqrt(m)
    df = m - 1
    t_crit = student_t_quantile(1.0 - f_alpha, df)
    lcb = mean_eff - t_crit * se

    if se <= 1e-15:
        t_stat = math.copysign(1e9, mean_eff) if abs(mean_eff) > 1e-15 else 0.0
        p_val = 0.0 if mean_eff > 0.0 else (1.0 if mean_eff < 0.0 else 0.5)
    else:
        t_stat = mean_eff / se
        p_val = 1.0 - student_t_cdf(t_stat, df)

    pos_frac = sum(1 for d in eff_gains if d > 0.0) / float(m)
    conf_pct = int(round((1.0 - f_alpha) * 100))

    if mean_eff < f_min_imp:
        passed = False
        reason = (
            f"paired_mean_below_min_improvement (mean_eff_gain={mean_eff:.6f} < "
            f"min_improvement={f_min_imp:.6f}, se={se:.6f})"
        )
    elif lcb < f_lcb_floor:
        passed = False
        reason = (
            f"paired_lcb_below_zero (mean_eff_gain={mean_eff:.6f}, lcb_{conf_pct}={lcb:.6f} < "
            f"{f_lcb_floor:.6f}, p={p_val:.4f}, se={se:.6f})"
        )
    elif pos_frac + 1e-12 < f_pos_min:
        passed = False
        reason = (
            f"paired_sign_inconsistent (positive_seeds={pos_frac:.2f} < "
            f"required={f_pos_min:.2f})"
        )
    else:
        passed = True
        reason = (
            f"paired_crn_confirmed (mean_eff_gain={mean_eff:.6f} >= {f_min_imp:.6f}, "
            f"lcb_{conf_pct}={lcb:.6f}, p={p_val:.4f}, se={se:.6f})"
        )

    return PairedGateSummary(
        seeds=tuple(int(s) for s in seeds),
        anchor_losses=tuple(round(x, 6) for x in anc),
        candidate_losses=tuple(round(x, 6) for x in cand),
        mdl_penalty=round(f_mdl, 6),
        paired_gains=tuple(round(x, 6) for x in eff_gains),
        mean_raw_gain=round(mean_raw, 6),
        mean_eff_gain=round(mean_eff, 6),
        std_paired_gain=round(sd, 6),
        se_paired_gain=round(se, 6),
        t_stat=round(t_stat, 4),
        p_value_one_sided=round(p_val, 6),
        lcb_eff_gain=round(lcb, 6),
        positive_fraction=round(pos_frac, 4),
        alpha=f_alpha,
        passed=passed,
        reason=reason,
    )


def _deterministic_laplace(secret_hex: str, query_index: int, tag: str, scale: float) -> float:
    """Cryptographically keyed Laplace(0, scale) draw invisible to the mutable genome."""
    f_scale = _require_finite("scale", scale)
    if f_scale <= 0.0:
        return 0.0
    msg = f"kensho-thresholdout/v2:{tag}:{int(query_index)}".encode("utf-8")
    digest = hmac.new(bytes.fromhex(secret_hex), msg, hashlib.sha256).digest()
    u_int = int.from_bytes(digest[:8], "big")
    u = ((u_int + 0.5) / float(1 << 64)) - 0.5
    sign = -1.0 if u < 0.0 else 1.0
    return -f_scale * sign * math.log(max(1.0 - 2.0 * abs(u), 1e-15))


@dataclass(frozen=True)
class ThresholdoutDecision:
    generalizes: bool
    overfit_gap_triggered: bool
    no_creep_passed: bool
    budget_cost: int
    reason: str


def evaluate_reusable_holdout(
    *,
    dev_anchor_loss: float,
    prev_verified_dev_loss: float,
    holdout_loss: float,
    prev_verified_holdout_loss: float,
    best_verified_holdout_loss: float,
    tolerance: float,
    thresholdout_sigma: float,
    secret_hex: str,
    query_index: int,
) -> ThresholdoutDecision:
    """Reusable Holdout (Thresholdout + No-Creep Ceiling) decision for Chamber B.

    - All decision boundaries carry symmetric HMAC-keyed Laplace jitter so adaptive
      callers cannot binary-search deterministic holdout edges.
    - Agent-facing `reason` strings emit zero floating-point tolerances or holdout
      deltas, preventing side-channel reconstruction of `holdout_loss` or `se_hold`.
    """
    f_dev = _require_finite("dev_anchor_loss", dev_anchor_loss)
    f_prev_dev = _require_finite("prev_verified_dev_loss", prev_verified_dev_loss)
    f_hold = _require_finite("holdout_loss", holdout_loss)
    f_prev_hold = _require_finite("prev_verified_holdout_loss", prev_verified_holdout_loss)
    f_best_hold = _require_finite("best_verified_holdout_loss", best_verified_holdout_loss)
    f_tol = max(1e-6, _require_finite("tolerance", tolerance))
    f_sigma = max(0.0, _require_finite("thresholdout_sigma", thresholdout_sigma))

    dev_gain = f_prev_dev - f_dev
    hold_gain = f_prev_hold - f_hold
    gen_gap = dev_gain - hold_gain

    eta_reg = _deterministic_laplace(secret_hex, query_index, "reg", f_sigma)
    eta_creep = _deterministic_laplace(secret_hex, query_index, "creep", f_sigma)
    eta_gap = _deterministic_laplace(secret_hex, query_index, "gap", 2.0 * f_sigma)

    noisy_reg_tol = max(0.25 * f_tol, f_tol + eta_reg)
    noisy_creep_tol = max(0.25 * f_tol, f_tol + eta_creep)
    noisy_gap_limit = max(0.50 * f_tol, 2.0 * f_tol + eta_gap)

    vs_prev_ok = f_hold <= f_prev_hold + noisy_reg_tol
    no_creep_ok = f_hold <= f_best_hold + noisy_creep_tol

    # Thresholdout generalization-gap check: blocks large Dev jumps whose Holdout
    # transfer collapses, while permitting genuine large breakthroughs where Holdout
    # captures a substantial fraction (>= 35%) of the Dev gain.
    substantial_transfer = (dev_gain > 0.0) and (hold_gain >= max(f_tol, 0.35 * dev_gain))
    gap_exceeded = (gen_gap > noisy_gap_limit) and (not substantial_transfer)

    if not vs_prev_ok:
        return ThresholdoutDecision(
            generalizes=False,
            overfit_gap_triggered=True,
            no_creep_passed=no_creep_ok,
            budget_cost=4,
            reason="reusable_holdout_regression_blocked",
        )
    if not no_creep_ok:
        return ThresholdoutDecision(
            generalizes=False,
            overfit_gap_triggered=True,
            no_creep_passed=False,
            budget_cost=4,
            reason="reusable_holdout_ratchet_creep_blocked",
        )
    if gap_exceeded:
        return ThresholdoutDecision(
            generalizes=False,
            overfit_gap_triggered=True,
            no_creep_passed=True,
            budget_cost=4,
            reason="thresholdout_generalization_gap_exceeded",
        )

    return ThresholdoutDecision(
        generalizes=True,
        overfit_gap_triggered=False,
        no_creep_passed=True,
        budget_cost=1,
        reason="reusable_holdout_generalized",
    )
