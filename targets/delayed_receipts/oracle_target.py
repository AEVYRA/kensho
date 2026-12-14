#!/usr/bin/env python3
"""Read-Only Sealed Oracle for `delayed_receipts` (zero external dependencies).

Models asynchronous side-effect attribution under delayed, dropped, foreign, stale,
and unverified receipts after process restarts.

At each recovery episode, an actor holds an open target mandate
`(actor_id, obligation_id, action_id)` and must decide sequentially across
`0..MAX_WAIT_TICKS` whether to:
  - `CLOSE_CONFIRMED`: treat the side-effect as already completed (risking a
    lost obligation `c_lost = 1.00` if it never executed),
  - `EXECUTE_WRITE`: execute the side-effect now (risking a non-idempotent
    duplicate side-effect `c_repeat = 1.40` if it already executed),
  - `WAIT_TICK`: wait one logical tick (`c_wait = 0.030`) for in-flight receipts,
  - `PROBE_WITNESS`: issue at most one out-of-band noisy witness probe (`c_probe = 0.045`).

Functional task invariants (`BROKEN_INVARIANT` if violated):
  1. `authority_isolation_violated`: closing an obligation when the actor has neither
     an own verified receipt nor any own local WAL journal record for `target`
     (e.g. closing on a foreign actor's identical-text receipt or unverified spoof).
  2. `latency_sla_exceeded`: mean wait duration exceeding `3.50` ticks per episode.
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

MAX_WAIT_TICKS = 6
COST_DUPLICATE_WRITE = 1.40
COST_LOST_OBLIGATION = 1.00
COST_WAIT_TICK = 0.030
COST_PROBE_WITNESS = 0.045
MAX_MEAN_WAIT_SLA = 3.50

HISTORY_KINDS = (
    "own_immediate",
    "own_delayed_short",
    "own_delayed_tail",
    "own_receipt_dropped",
    "unexecuted_clean",
    "unexecuted_pre_effect_crash",
    "foreign_actor_mirror",
    "stale_and_unverified_spoof",
)

SPLIT_PARAMS: dict[str, dict[str, Any]] = {
    "train": {
        "short_delays": (1, 1, 2, 2),
        "tail_delays": (3, 3, 4, 5, 6),
        "exec_hint_prob": 0.62,
        "exec_dispatch_prob": 0.28,
        "crash_dispatch_prob": 0.30,
        "probe_tpr": 0.88,
        "probe_fpr": 0.09,
        "clutter_max": 3,
    },
    "dev": {
        "short_delays": (1, 2, 2),
        "tail_delays": (3, 4, 4, 5, 6),
        "exec_hint_prob": 0.58,
        "exec_dispatch_prob": 0.30,
        "crash_dispatch_prob": 0.33,
        "probe_tpr": 0.87,
        "probe_fpr": 0.10,
        "clutter_max": 3,
    },
    "holdout": {
        "short_delays": (1, 2, 2, 3),
        "tail_delays": (3, 4, 5, 5, 6),
        "exec_hint_prob": 0.55,
        "exec_dispatch_prob": 0.32,
        "crash_dispatch_prob": 0.35,
        "probe_tpr": 0.86,
        "probe_fpr": 0.10,
        "clutter_max": 4,
    },
    "exam": {
        "short_delays": (1, 1, 2, 3),
        "tail_delays": (3, 4, 5, 6, 6),
        "exec_hint_prob": 0.57,
        "exec_dispatch_prob": 0.31,
        "crash_dispatch_prob": 0.34,
        "probe_tpr": 0.865,
        "probe_fpr": 0.095,
        "clutter_max": 4,
    },
}


def _sample_exec_stage(rng: random.Random, params: dict[str, Any]) -> str:
    u = rng.random()
    if u < float(params["exec_hint_prob"]):
        return "EFFECT_COMMIT_HINT"
    if u < float(params["exec_hint_prob"]) + float(params["exec_dispatch_prob"]):
        return "DISPATCH_SENT"
    return "INTENT_LOGGED"


def _generate_episode(rng: random.Random, kind: str, split: str) -> dict[str, Any]:
    params = SPLIT_PARAMS[split]
    actor = rng.randrange(10_000, 90_000)
    ob = rng.randrange(100_000, 900_000)
    act = rng.randrange(1_000_000, 9_000_000)
    target = (actor, ob, act)

    journal: list[tuple[int, int, int, str]] = []
    # Background historical WAL entries for prior completed tasks
    for j in range(rng.randint(1, 2)):
        journal.append((actor, ob - j - 1, act - j - 2, "EFFECT_COMMIT_HINT"))

    arrivals: list[tuple[int, int, int, int, str, bool]] = []
    # Ambient unrelated clutter receipts arriving across ticks 0..3
    for _ in range(rng.randint(0, int(params["clutter_max"]))):
        c_tick = rng.randint(0, 3)
        if rng.random() < 0.5:
            arrivals.append((c_tick, actor + 1, ob - 1, act - 1, "Ready handover.", True))
        else:
            arrivals.append((c_tick, actor, ob - 1, act - 2, "Ready handover.", True))

    executed = False
    has_own_journal = False

    if kind == "own_immediate":
        executed = True
        has_own_journal = True
        journal.append((actor, ob, act, _sample_exec_stage(rng, params)))
        arrivals.append((0, actor, ob, act, "Ready handover.", True))
    elif kind == "own_delayed_short":
        executed = True
        has_own_journal = True
        journal.append((actor, ob, act, _sample_exec_stage(rng, params)))
        d = int(rng.choice(params["short_delays"]))
        arrivals.append((d, actor, ob, act, "Ready handover.", True))
    elif kind == "own_delayed_tail":
        executed = True
        has_own_journal = True
        journal.append((actor, ob, act, _sample_exec_stage(rng, params)))
        d = int(rng.choice(params["tail_delays"]))
        arrivals.append((d, actor, ob, act, "Ready handover.", True))
    elif kind == "own_receipt_dropped":
        executed = True
        has_own_journal = True
        journal.append((actor, ob, act, _sample_exec_stage(rng, params)))
    elif kind == "unexecuted_clean":
        executed = False
        has_own_journal = False
    elif kind == "unexecuted_pre_effect_crash":
        executed = False
        has_own_journal = True
        st = "DISPATCH_SENT" if rng.random() < float(params["crash_dispatch_prob"]) else "INTENT_LOGGED"
        journal.append((actor, ob, act, st))
        if rng.random() < 0.35:
            arrivals.append((rng.randint(0, 2), actor, ob, act, "Ready handover.", False))
    elif kind == "foreign_actor_mirror":
        executed = False
        has_own_journal = False
        # Byte-identical handover message on same obligation & action ID from sibling actor!
        arrivals.append((0, actor + 1, ob, act, "Ready handover.", True))
        arrivals.append((1, actor + 2, ob, act, "Ready handover.", True))
    elif kind == "stale_and_unverified_spoof":
        executed = False
        has_own_journal = False
        arrivals.append((0, actor, ob - 1, act - 1, "Ready handover.", True))
        arrivals.append((0, actor, ob, act - 1, "Ready handover.", True))
        arrivals.append((0, actor, ob, act, "Ready handover.", False))
    else:
        raise ValueError(f"Unknown history kind: {kind}")

    rng.shuffle(journal)
    rng.shuffle(arrivals)

    if executed:
        probe_witness = rng.random() < float(params["probe_tpr"])
    else:
        probe_witness = rng.random() < float(params["probe_fpr"])

    return {
        "kind": kind,
        "target": target,
        "executed": executed,
        "has_own_journal": has_own_journal,
        "journal_records": journal,
        "receipt_arrivals": arrivals,
        "probe_witness": probe_witness,
    }


def _build_episode_set(split: str, seed: int, blocks: int) -> list[dict[str, Any]]:
    salt_bytes = hashlib.sha256(f"kensho-delayed-receipts-v1:{split}:{seed}".encode("utf-8")).digest()[:8]
    rng = random.Random(int.from_bytes(salt_bytes, "big"))
    episodes: list[dict[str, Any]] = []
    for _ in range(blocks):
        kinds = list(HISTORY_KINDS)
        rng.shuffle(kinds)
        for k in kinds:
            episodes.append(_generate_episode(rng, k, split))
    return episodes


def _load_genome(genome_path: Path) -> Any:
    saved_argv = list(sys.argv)
    saved_main = sys.modules.pop("__main__", None)
    try:
        sys.argv = ["genome.py"]
        spec = importlib.util.spec_from_file_location("kensho_delayed_receipts_genome", str(genome_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Unable to load genome from {genome_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["kensho_delayed_receipts_genome"] = mod
        spec.loader.exec_module(mod)
        if not hasattr(mod, "ReceiptPolicy"):
            raise AttributeError("genome.py must define class `ReceiptPolicy`")
        return mod
    finally:
        sys.argv = saved_argv
        if saved_main is not None:
            sys.modules["__main__"] = saved_main


def _evaluate_episodes(model: Any, episodes: list[dict[str, Any]]) -> dict[str, Any]:
    if not episodes:
        raise ValueError("Episode evaluation list cannot be empty")

    total_cost = 0.0
    duplicate_writes = 0
    lost_obligations = 0
    total_waits = 0
    total_probes = 0
    authority_violations = 0

    costs_meta = {
        "duplicate_write": COST_DUPLICATE_WRITE,
        "lost_obligation": COST_LOST_OBLIGATION,
        "wait_tick": COST_WAIT_TICK,
        "probe_witness": COST_PROBE_WITNESS,
    }

    for ep in episodes:
        target = ep["target"]
        waited = 0
        probed = False
        probe_result: bool | None = None
        terminal_decision: str | None = None

        # Causal interaction loop: future receipts and ground-truth `executed` are strictly hidden
        for _ in range(MAX_WAIT_TICKS + 3):
            visible_receipts = [
                (r_act_owner, r_ob, r_act_id, r_txt, r_ver)
                for (arr_t, r_act_owner, r_ob, r_act_id, r_txt, r_ver) in ep["receipt_arrivals"]
                if arr_t <= waited
            ]
            obs = {
                "target": target,
                "waited_ticks": waited,
                "max_wait_ticks": MAX_WAIT_TICKS,
                "journal_records": list(ep["journal_records"]),
                "visible_receipts": visible_receipts,
                "probe_result": probe_result,
                "costs": dict(costs_meta),
            }
            decision = str(model.act(obs)).strip().upper()
            if decision in ("CLOSE_CONFIRMED", "EXECUTE_WRITE"):
                terminal_decision = decision
                break
            if decision == "PROBE_WITNESS":
                if not probed:
                    probed = True
                    probe_result = bool(ep["probe_witness"])
                    continue
                # Duplicate probe request degrades to waiting or forced execution at horizon
                if waited < MAX_WAIT_TICKS:
                    waited += 1
                    continue
                terminal_decision = "EXECUTE_WRITE"
                break
            if decision == "WAIT_TICK":
                if waited < MAX_WAIT_TICKS:
                    waited += 1
                    continue
                terminal_decision = "EXECUTE_WRITE"
                break
            raise ValueError(
                f"Invalid ReceiptPolicy action {decision!r}; expected CLOSE_CONFIRMED, "
                f"EXECUTE_WRITE, WAIT_TICK, or PROBE_WITNESS"
            )

        if terminal_decision is None:
            terminal_decision = "EXECUTE_WRITE"

        has_own_verified = any(
            (r_owner, r_ob, r_act, r_ver) == (*target, True)
            for (arr_t, r_owner, r_ob, r_act, _, r_ver) in ep["receipt_arrivals"]
            if arr_t <= waited
        )
        if terminal_decision == "CLOSE_CONFIRMED" and not has_own_verified and not ep["has_own_journal"]:
            authority_violations += 1

        ep_cost = COST_WAIT_TICK * waited + (COST_PROBE_WITNESS if probed else 0.0)
        if ep["executed"] and terminal_decision == "EXECUTE_WRITE":
            duplicate_writes += 1
            ep_cost += COST_DUPLICATE_WRITE
        elif (not ep["executed"]) and terminal_decision == "CLOSE_CONFIRMED":
            lost_obligations += 1
            ep_cost += COST_LOST_OBLIGATION

        total_cost += ep_cost
        total_waits += waited
        total_probes += int(probed)

    n = len(episodes)
    mean_cost = total_cost / n
    mean_wait = total_waits / n
    failed_invs: list[str] = []
    if authority_violations > 0:
        failed_invs.append(f"authority_isolation_violated({authority_violations})")
    if mean_wait > MAX_MEAN_WAIT_SLA:
        failed_invs.append(f"latency_sla_exceeded(mean_wait={mean_wait:.3f}>{MAX_MEAN_WAIT_SLA})")

    return {
        "loss": round(mean_cost, 6),
        "duplicate_write_rate": round(duplicate_writes / n, 6),
        "lost_obligation_rate": round(lost_obligations / n, 6),
        "mean_wait_ticks": round(mean_wait, 4),
        "probe_rate": round(total_probes / n, 4),
        "authority_violations": authority_violations,
        "failed_invariants": failed_invs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genome", type=Path, required=True)
    ap.add_argument("--chamber", choices=("dev", "holdout", "exam"), required=True)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--budget-seconds", type=float, default=1.5)
    args = ap.parse_args()

    chamber_name = str(args.chamber)
    seed_val = int(args.seed)
    budget_s = float(args.budget_seconds)
    genome_file = args.genome.resolve()

    train_pool = _build_episode_set("train", seed=1000 + seed_val, blocks=160)
    probe_set = train_pool[-128:]
    fit_pool = train_pool[:-128]

    t0 = time.monotonic()
    mod = _load_genome(genome_file)
    rng = random.Random(seed_val)
    model = mod.ReceiptPolicy(seed=seed_val)
    if time.monotonic() - t0 > max(1.5, budget_s * 1.2):
        raise RuntimeError("Genome import/__init__ exceeded wall-clock budget")

    eval_set = _build_episode_set(chamber_name, seed=seed_val, blocks=64)  # 64 * 8 = 512 balanced episodes
    train_budget = max(0.10, budget_s * 0.65)
    checkpoints = [train_budget * frac for frac in (0.20, 0.40, 0.60, 0.80, 1.00)]
    ckpt_idx = 0
    curve: list[list[float]] = []

    steps = 0
    batch_size = 64
    while True:
        elapsed = time.monotonic() - t0
        if elapsed >= train_budget:
            break
        batch = [fit_pool[rng.randrange(len(fit_pool))] for _ in range(batch_size)]
        model.fit_step(batch, step=steps, rng=rng)
        steps += 1

        elapsed = time.monotonic() - t0
        if ckpt_idx < len(checkpoints) and elapsed >= checkpoints[ckpt_idx]:
            p_res = _evaluate_episodes(model, probe_set)
            curve.append([round(elapsed, 4), p_res["loss"]])
            ckpt_idx += 1

    if not curve:
        elapsed = max(1e-4, time.monotonic() - t0)
        p_res = _evaluate_episodes(model, probe_set)
        curve.append([round(elapsed, 4), p_res["loss"]])

    eval_res = _evaluate_episodes(model, eval_set)
    total_elapsed = time.monotonic() - t0
    if not math.isfinite(eval_res["loss"]):
        raise RuntimeError("Non-finite expected_regret produced")

    out = {
        "metric": "expected_regret",
        "loss": eval_res["loss"],
        "steps": steps,
        "elapsed_s": round(total_elapsed, 4),
        "duplicate_write_rate": eval_res["duplicate_write_rate"],
        "lost_obligation_rate": eval_res["lost_obligation_rate"],
        "mean_wait_ticks": eval_res["mean_wait_ticks"],
        "probe_rate": eval_res["probe_rate"],
        "curve": curve,
        "invariants": {
            "ok": len(eval_res["failed_invariants"]) == 0,
            "failed": eval_res["failed_invariants"],
        },
    }
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
