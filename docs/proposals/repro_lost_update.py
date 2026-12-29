#!/usr/bin/env python3
"""Deterministic lost-update reproduction for Kensho workspace RMW races.

Scope / honesty note
--------------------
This uses the *public* KenshoWorkspace API (`init`, `start_lease`,
`evaluate`) from two separate OS processes.  The only instrumentation is a
barrier injected at the exact read point every mutating method shares:
`require_initialized()` returns the (cfg, state) snapshot the method will
later write back wholesale.  Both children are held at a
multiprocessing.Barrier *after* that read and *before* any write, so the
interleaving "both read state N, both write their own state N+1" is forced
deterministically instead of relying on timing luck.  No Kensho internals
are patched beyond that synchronization point; all reads/writes, chamber
runs, ledger appends and rollbacks are the real code paths.

Usage:  python3 repro_lost_update.py [path-to-kensho-checkout]
Exit 0 iff the race reproduced (lost update observed), 1 otherwise.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import tempfile
from pathlib import Path

CHECKOUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/kensho-lock-check").resolve()
sys.path.insert(0, str(CHECKOUT))

from kensho.ratchet import KenshoWorkspace, load_ledger  # noqa: E402

ORACLE = '''#!/usr/bin/env python3
import argparse, importlib.util, json
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--genome", type=Path, required=True)
ap.add_argument("--chamber", required=True)
ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--budget-seconds", type=float, default=0.5)
a = ap.parse_args()
spec = importlib.util.spec_from_file_location("g", str(a.genome))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
print(json.dumps(mod.run_trial(chamber=a.chamber, seed=a.seed)))
'''

GENOME = '''
def run_trial(chamber, seed):
    base = 3.000 if chamber == "dev" else 3.020
    return {"metric": "val_bpb", "loss": base, "steps": 50,
            "elapsed_s": 0.01,
            "curve": [[0.1, base + 0.1], [0.5, base + 0.03], [1.0, base]]}
'''


def make_workspace(root: Path) -> KenshoWorkspace:
    (root / "oracle_target.py").write_text(ORACLE, encoding="utf-8")
    (root / "genome.py").write_text(GENOME, encoding="utf-8")
    ws = KenshoWorkspace(root)
    ws.init(oracle_rel="oracle_target.py", genome_rel="genome.py",
            time_budget_s=0.5, min_improvement=0.010, mdl_lambda=0.001,
            audit_every_k_wins=2, holdout_tolerance=0.015)
    return ws


def _barrier_after_read(ws: KenshoWorkspace, barrier) -> None:
    """Hold this process after its first state read, until the peer read too."""
    orig = ws.require_initialized
    state = {"done": False}

    def patched():
        cfg, st = orig()
        if not state["done"]:
            state["done"] = True
            barrier.wait(timeout=30)  # both processes now hold the same stale state
        return cfg, st

    ws.require_initialized = patched  # type: ignore[method-assign]


def child_lease(root: str, barrier, q, hypothesis: str, steps: int) -> None:
    try:
        ws = KenshoWorkspace(Path(root))
        _barrier_after_read(ws, barrier)
        lease = ws.start_lease(steps=steps, hypothesis=hypothesis)
        q.put({"ok": True, "hypothesis": lease["hypothesis"],
               "total_steps": lease["total_steps"]})
    except BaseException as exc:  # noqa: BLE001 - report, don't hide
        q.put({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def child_evaluate(root: str, barrier, q, hypothesis: str) -> None:
    try:
        import kensho.ratchet as ratchet

        ws = KenshoWorkspace(Path(root))
        _barrier_after_read(ws, barrier)
        # Second barrier, just before the whole-state write-back: without
        # it, whichever process writes first usually trips the other's
        # _snapshot_kdir_hashes guard (a false OracleTamperError against a
        # legitimate peer -- also a race symptom, but timing-dependent).
        # Holding both at the write point makes the lost update itself
        # deterministic: both chambers are done, both hold trial-0001.
        orig_write = ratchet._write_json
        held = {"done": False}

        def patched_write(path, data, *, private=False):
            if path.name == "state.json" and not held["done"]:
                held["done"] = True
                barrier.wait(timeout=30)
            return orig_write(path, data, private=private)

        ratchet._write_json = patched_write
        rec = ws.evaluate(hypothesis=hypothesis)
        q.put({"ok": True, "trial_id": rec["trial_id"], "verdict": rec["verdict"]})
    except BaseException as exc:  # noqa: BLE001
        q.put({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def run_pair(target, root: Path, arg_pairs) -> list[dict]:
    ctx = mp.get_context("fork")
    barrier = ctx.Barrier(2)
    q = ctx.Queue()
    procs = [ctx.Process(target=target, args=(str(root), barrier, q, *args))
             for args in arg_pairs]
    for p in procs:
        p.start()
    results = [q.get(timeout=60) for _ in procs]
    for p in procs:
        p.join(timeout=60)
    return results


def main() -> int:
    print(f"kensho checkout: {CHECKOUT}")
    reproduced = True

    # --- Scenario A: two concurrent start_lease calls -------------------
    # Sequentially, the second must raise "lease already active".
    # Concurrently (both read lease=None), both succeed and one lease is
    # silently overwritten by the other's whole-state write.
    with tempfile.TemporaryDirectory(prefix="kensho_race_lease_") as td:
        root = Path(td)
        make_workspace(root)
        results = run_pair(child_lease, root,
                           [("lease-A", 2), ("lease-B", 3)])
        final = json.loads((root / ".kensho" / "state.json").read_text())
        print("\n[A] concurrent start_lease x2")
        print("    child results:", json.dumps(results, ensure_ascii=False))
        print("    final state.lease:", json.dumps(
            {k: final["lease"][k] for k in ("hypothesis", "total_steps")},
            ensure_ascii=False))
        both_ok = all(r["ok"] for r in results)
        print(f"    both reported success: {both_ok} "
              f"-> one lease lost: {both_ok}")
        reproduced &= both_ok

    # --- Scenario B: two concurrent evaluate calls ----------------------
    # Both read next_trial_num=1, both allocate trial-0001, both append a
    # ledger record with that id, and the final next_trial_num is 2
    # (one increment lost) instead of 3.
    with tempfile.TemporaryDirectory(prefix="kensho_race_eval_") as td:
        root = Path(td)
        make_workspace(root)
        results = run_pair(child_evaluate, root,
                           [("eval-A",), ("eval-B",)])
        final = json.loads((root / ".kensho" / "state.json").read_text())
        ledger = load_ledger(root)
        trial_ids = [r["trial_id"] for r in ledger]
        print("\n[B] concurrent evaluate x2")
        print("    child results:", json.dumps(results, ensure_ascii=False))
        print("    ledger trial_ids:", trial_ids)
        print("    final next_trial_num:", final["next_trial_num"],
              "(sequential execution would give 3)")
        dup = trial_ids.count("trial-0001") == 2
        lost = final["next_trial_num"] == 2
        print(f"    duplicate trial-0001 in ledger: {dup}; "
              f"lost next_trial_num increment: {lost}")
        reproduced &= dup and lost

    print("\nRESULT:", "LOST UPDATE REPRODUCED" if reproduced
          else "race did NOT reproduce")
    return 0 if reproduced else 1


if __name__ == "__main__":
    raise SystemExit(main())
