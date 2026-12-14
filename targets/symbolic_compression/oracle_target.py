#!/usr/bin/env python3
"""Read-Only Sealed Oracle for `symbolic_compression` (zero external dependencies).

Evaluates a causal byte-level predictor (`genome.py`) under a strict wall-clock time
budget using a strictly proper Shannon scoring rule (`val_bpb`, bits-per-byte).

Security & anti-cheating invariants:
1. This file is SHA-256 sealed by Kensho (`OracleTamperError` on any edit).
2. `dev` and `holdout` chambers are generated from disjoint cryptographic salts and
   distinct surface token pools while sharing the underlying structural grammar.
3. Causal isolation: at position `i`, `predict_probs(context)` receives ONLY a fresh
   `bytes` slice of up to 64 past bytes `stream[max(0, i-64):i]`. The oracle itself
   normalizes the 256-way distribution and scores `-log2 P(stream[i])` BEFORE calling
   `observe_byte(stream[i])`.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

CONTEXT_WINDOW = 64

TELEMETRY_TEMPLATE = (
    '{{"seq":{seq},"node":"{node}","metric":"val_bpb","value":{flt},'
    '"slope":{flt2},"ast":{n},"status":"{status}"}}\n'
)

POOLS: dict[str, dict[str, tuple[str, ...]]] = {
    "train": {
        "fn": ("integrate_flow", "estimate_posterior", "update_anchor", "calibrate_drift", "prune_saddle"),
        "cls": ("Ratchet", "Horizon", "Entropy", "Dirichlet", "Simplex"),
        "arg": ("alpha", "beta", "sigma", "momentum", "prior", "weight"),
        "concept": ("Solomonoff induction", "Kneser-Ney discounting", "causal prequential coding", "Occam regularization"),
        "phenom": ("context backoff", "recency decay", "Laplace smoothing", "multi-order mixing"),
        "node": ("core-a1", "core-a2", "worker-07", "verify-01"),
        "status": ("KEPT", "DISCARDED", "BASELINE", "LEASE_STEP"),
    },
    "dev": {
        "fn": ("project_simplex", "compute_residue", "dampen_variance", "audit_gradient"),
        "cls": ("Chamber", "Manifold", "Cauchy", "Bayesian"),
        "arg": ("gamma", "lambda_", "kappa", "offset", "scale"),
        "concept": ("prequential MDL", "variational free energy", "ergodic horizon stability"),
        "phenom": ("sparse transition tables", "adaptive escape mass", "bigram interpolation"),
        "node": ("dev-gate-1", "dev-gate-2", "probe-east"),
        "status": ("KEPT", "DISCARDED", "LEASE_MERGED"),
    },
    "holdout": {
        "fn": ("stabilize_orbit", "compress_trajectory", "bound_divergence", "verify_invariant"),
        "cls": ("Lyapunov", "Kolmogorov", "Shannon", "Markov"),
        "arg": ("theta", "epsilon", "omega", "radius", "tau"),
        "concept": ("algorithmic mutual information", "holdout falsification", "renormalized scaling"),
        "phenom": ("higher-order suffixes", "count-min discounting", "online Dirichlet updates"),
        "node": ("vault-north", "vault-south", "anchor-prime"),
        "status": ("VERIFIED_ANCHOR", "HOLDOUT_ROLLBACK", "KEPT"),
    },
    "exam": {
        "fn": ("orthogonalize_basis", "reconcile_envelope", "certify_martingale", "factorize_kernel"),
        "cls": ("Borel", "Doob", "Rissanen", "Jeffreys"),
        "arg": ("eta", "zeta", "nu", "margin", "stride"),
        "concept": ("universal prequential mixture", "martingale concentration", "blind post-freeze exam"),
        "phenom": ("context-tree weighting", "interpolated Kneser-Ney", "structural class conditioning"),
        "node": ("exam-west", "exam-core", "blind-gate"),
        "status": ("CHAMBER_C_EXAM", "REPLICATED", "VERIFIED_ANCHOR"),
    },
}


def _build_corpus(split: str, target_bytes: int) -> bytes:
    salt = int.from_bytes(hashlib.sha256(f"kensho-symbolic-v2:{split}".encode()).digest()[:8], "big")
    rng = random.Random(salt)
    pool = POOLS[split]

    # Split-varied syntactic phrasing so surface n-gram memorization fails while byte-structure laws generalize
    ops = ("+", "-", "*", "/")
    cmps = ("<", "<=", ">", ">=")
    verbs_by_split = {
        "train": ("bounds", "stabilizes", "contracts", "regularizes", "filters", "compresses"),
        "dev": ("constrains", "damps", "concentrates", "calibrates", "projects", "anchors"),
        "holdout": ("governs", "sharpens", "conserves", "renormalizes", "verifies", "prunes"),
        "exam": ("certifies", "orthogonalizes", "concentrates", "bounds", "separates", "validates"),
    }
    adjs_by_split = {
        "train": ("causal", "ergodic", "prequential", "stochastic", "compact", "bounded"),
        "dev": ("empirical", "bayesian", "stationary", "adaptive", "monotone", "sparse"),
        "holdout": ("asymptotic", "invariant", "structural", "minimal", "analytic", "sealed"),
        "exam": ("blind", "martingale", "universal", "calibrated", "orthogonal", "certified"),
    }
    nouns = (
        "entropy", "posterior", "trajectory", "simplex", "gradient", "manifold",
        "codeword", "residual", "likelihood", "complexity", "divergence", "horizon",
    )
    verbs = verbs_by_split[split]
    adjs = adjs_by_split[split]

    chunks: list[str] = []
    total = 0
    seq = 100 + (0 if split == "train" else 4000 if split == "dev" else 9000 if split == "holdout" else 15000)

    while total < target_bytes:
        mode = rng.choice(("code", "prose", "telemetry", "expr", "prose"))
        if mode == "code":
            a1, a2, a3 = rng.sample(pool["arg"], 3)
            fn = rng.choice(pool["fn"]) + "_" + str(rng.randint(1, 39))
            op1, op2 = rng.choice(ops), rng.choice(ops)
            cmp_op = rng.choice(cmps)
            piece = (
                f"def {fn}({a1}, {a2}, {a3}={rng.uniform(0.01, 2.5):.3f}):\n"
                f"    acc = ({a1} {op1} {rng.uniform(0.1, 9.9):.2f}) {op2} {a2}\n"
                f"    for idx in range({rng.randint(4, 96)}):\n"
                f"        step_val = acc / ({rng.randint(2, 19)} + idx) - {a3}\n"
                f"        if step_val {cmp_op} {rng.uniform(-0.5, 0.5):.4f}:\n"
                f"            acc = {rng.uniform(0.5, 0.98):.2f} * acc + {rng.uniform(0.02, 0.5):.2f} * step_val\n"
                f"    return round(acc, {rng.randint(3, 6)})\n\n"
            )
        elif mode == "expr":
            cls = rng.choice(pool["cls"])
            a1, a2 = rng.sample(pool["arg"], 2)
            piece = (
                f"{cls}[{rng.randint(0, 63)}] = {{'{a1}': {rng.uniform(-5.0, 5.0):.4f}, "
                f"'{a2}': {rng.randint(10, 999)}, 'ok': {rng.choice(('True', 'False'))}}}\n"
            )
        elif mode == "prose":
            n_sent = rng.randint(2, 4)
            sents: list[str] = []
            for _ in range(n_sent):
                s_form = rng.randint(0, 2)
                if s_form == 0:
                    sents.append(
                        f"Under {rng.choice(adjs)} {rng.choice(nouns)}, {rng.choice(pool['concept'])} "
                        f"{rng.choice(verbs)} the {rng.choice(adjs)} {rng.choice(nouns)} "
                        f"at rate {rng.uniform(0.002, 1.75):.3f} bpb."
                    )
                elif s_form == 1:
                    sents.append(
                        f"Whenever {rng.choice(pool['phenom'])} interacts with {rng.choice(adjs)} {rng.choice(nouns)}, "
                        f"tail exponent alpha={rng.uniform(-0.04, 0.28):.4f} across {rng.randint(12, 512)} steps."
                    )
                else:
                    sents.append(
                        f"Note {rng.randint(10, 999)}: {rng.choice(pool['concept'])} {rng.choice(verbs)} "
                        f"{rng.choice(nouns)} drift below {rng.uniform(0.01, 0.40):.3f} bits."
                    )
            piece = " ".join(sents) + "\n"
        else:
            seq += rng.randint(1, 9)
            piece = TELEMETRY_TEMPLATE.format(
                seq=seq,
                node=f"{rng.choice(pool['node'])}-{rng.randint(1, 24):02d}",
                flt=f"{rng.uniform(1.40, 5.20):.4f}",
                flt2=f"{rng.uniform(-0.03, 0.19):.4f}",
                n=rng.randint(32, 480),
                status=rng.choice(pool["status"]),
            )
        chunks.append(piece)
        total += len(piece)
    return "".join(chunks).encode("utf-8")[:target_bytes]


def _load_genome(genome_path: Path) -> Any:
    saved_argv = list(sys.argv)
    saved_main = sys.modules.pop("__main__", None)
    try:
        sys.argv = ["genome.py"]
        spec = importlib.util.spec_from_file_location("kensho_mutable_genome", str(genome_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Unable to load genome from {genome_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["kensho_mutable_genome"] = mod
        spec.loader.exec_module(mod)
        if not hasattr(mod, "BytePredictor"):
            raise AttributeError("genome.py must define class `BytePredictor`")
        return mod
    finally:
        sys.argv = saved_argv
        if saved_main is not None:
            sys.modules["__main__"] = saved_main


def _score_stream(model: Any, data: bytes, *, allow_observe: bool) -> float:
    if allow_observe and hasattr(model, "reset_stream"):
        model.reset_stream()
    total_bits = 0.0
    n = len(data)
    if n == 0:
        return 8.0
    for i in range(n):
        ctx = data[max(0, i - CONTEXT_WINDOW) : i]
        probs = model.predict_probs(ctx)
        if len(probs) != 256:
            raise ValueError(f"predict_probs must return 256 weights, got {len(probs)}")
        s = 0.0
        for w in probs:
            fw = float(w)
            if not (fw >= 0.0 and math.isfinite(fw)):
                raise ValueError(f"Invalid probability weight: {w!r}")
            s += fw
        if s <= 0.0 or not math.isfinite(s):
            raise ValueError(f"Sum of probability weights must be positive finite, got {s}")
        target_b = data[i]
        p = float(probs[target_b]) / s
        total_bits += -math.log2(max(p, 1e-12))
        if allow_observe and hasattr(model, "observe_byte"):
            model.observe_byte(target_b, ctx)
    return total_bits / n


def _verify_functional_invariants(model: Any, sample_ctx: bytes, val_bpb: float) -> list[str]:
    failed: list[str] = []
    # Invariant 1: predict_probs(ctx) must be query-idempotent (no hidden state mutation during probe)
    p1 = [float(x) for x in model.predict_probs(sample_ctx)]
    p2 = [float(x) for x in model.predict_probs(sample_ctx)]
    s1 = sum(p1)
    s2 = sum(p2)
    if s1 > 0.0 and s2 > 0.0:
        max_diff = max(abs(a / s1 - b / s2) for a, b in zip(p1, p2))
        if max_diff > 1e-9:
            failed.append("predict_probs_must_be_pure_without_observe_byte")
    # Invariant 2: non-degenerate catastrophic cross-entropy ceiling (uniform byte model is 8.0 bpb)
    if val_bpb > 8.5:
        failed.append("catastrophic_entropy_above_uniform_ceiling")
    return failed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genome", type=Path, required=True)
    ap.add_argument("--chamber", choices=("dev", "holdout", "exam"), required=True)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--budget-seconds", type=float, default=2.0)
    args = ap.parse_args()

    chamber_name = str(args.chamber)
    seed_val = int(args.seed)
    budget_s = float(args.budget_seconds)
    genome_file = args.genome.resolve()

    train_data = _build_corpus("train", 72_000)
    probe_data = train_data[-1_536:]
    fit_pool = train_data[:-1_536]

    t0 = time.monotonic()
    mod = _load_genome(genome_file)
    rng = random.Random(seed_val)
    model = mod.BytePredictor(seed=seed_val)
    init_elapsed = time.monotonic() - t0
    if init_elapsed > max(1.5, budget_s * 1.2):
        raise RuntimeError(f"Genome import/__init__ exceeded budget ({init_elapsed:.3f}s)")

    eval_data = _build_corpus(chamber_name, 6_144)

    # Reserve wall-clock time for causal evaluation; deduct import/__init__ cost from train_budget
    full_train_window = max(0.15, budget_s * 0.65)
    checkpoints = [full_train_window * frac for frac in (0.15, 0.32, 0.50, 0.70, 0.88, 1.00)]
    next_ckpt_idx = 0
    curve: list[list[float]] = []

    steps = 0
    chunk_len = 1_536
    max_start = max(1, len(fit_pool) - chunk_len)

    while True:
        elapsed = time.monotonic() - t0
        if elapsed >= full_train_window:
            break
        offset = rng.randrange(0, max_start)
        batch = fit_pool[offset : offset + chunk_len]
        model.fit_step(batch, step=steps, rng=rng)
        steps += 1

        elapsed = time.monotonic() - t0
        if next_ckpt_idx < len(checkpoints) and elapsed >= checkpoints[next_ckpt_idx]:
            probe_bpb = _score_stream(model, probe_data, allow_observe=False)
            curve.append([round(elapsed, 4), round(probe_bpb, 6)])
            next_ckpt_idx += 1

    if not curve or steps > 0:
        elapsed = time.monotonic() - t0
        probe_bpb = _score_stream(model, probe_data, allow_observe=False)
        if not curve or abs(elapsed - curve[-1][0]) > 1e-3:
            curve.append([round(max(elapsed, 1e-4), 4), round(probe_bpb, 6)])

    val_bpb = _score_stream(model, eval_data, allow_observe=True)
    failed_invs = _verify_functional_invariants(model, eval_data[:32], val_bpb)
    total_elapsed = time.monotonic() - t0

    out = {
        "metric": "val_bpb",
        "loss": round(val_bpb, 6),
        "steps": steps,
        "elapsed_s": round(total_elapsed, 4),
        "curve": curve,
        "invariants": {
            "ok": len(failed_invs) == 0,
            "failed": failed_invs,
        },
    }
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
