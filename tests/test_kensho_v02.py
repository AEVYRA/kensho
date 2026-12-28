"""Unit and integration test suite for Kensho v0.2.0 scientific invariants."""
from __future__ import annotations

import contextlib
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import stat
import tempfile
import textwrap
import unittest
from unittest import mock

from kensho.capsules import CapsuleIntegrityError, verify_replication_capsule
from kensho.cli import main as cli_main
from kensho.laws import verify_laws
from kensho.oracle import OracleTamperError
from kensho.ratchet import (
    ExamAlreadyOpenedError,
    HoldoutBudgetExhaustedError,
    KenshoWorkspace,
    _write_json,
    load_ledger,
)
from kensho.stats import student_t_cdf, student_t_quantile


V02_MOCK_ORACLE = '''#!/usr/bin/env python3
"""Three-chamber mock oracle with large common seed offset + functional invariants."""
from __future__ import annotations
import argparse, importlib.util, json
from pathlib import Path

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genome", type=Path, required=True)
    ap.add_argument("--chamber", choices=("dev", "holdout", "exam"), required=True)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--budget-seconds", type=float, default=0.5)
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("g_v02", str(args.genome))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.run_trial(chamber=args.chamber, seed=args.seed)
    print(json.dumps(out))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''

EXTERNAL_CHECKS_SCRIPT = '''#!/usr/bin/env python3
"""Sealed external functional invariant suite."""
from __future__ import annotations
import argparse, importlib.util, json
from pathlib import Path

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genome", type=Path, required=True)
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("g_chk", str(args.genome))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    allow = getattr(mod, "SAFETY_INVARIANT_OK", True)
    print(json.dumps({"ok": bool(allow), "failed": [] if allow else ["external_safety_contract_broken"]}))
    return 0 if allow else 1

if __name__ == "__main__":
    raise SystemExit(main())
'''


def _make_v02_genome(
    dev_base: float,
    holdout_base: float,
    exam_base: float | None = None,
    *,
    per_seed_bonus: dict[int, float] | None = None,
    oracle_inv_ok: bool = True,
    ext_safety_ok: bool = True,
) -> str:
    ex = holdout_base + 0.01 if exam_base is None else exam_base
    bonus = per_seed_bonus or {}
    return textwrap.dedent(
        f"""
        SAFETY_INVARIANT_OK = {ext_safety_ok!r}
        PER_SEED_BONUS = {bonus!r}

        def run_trial(chamber: str, seed: int) -> dict:
            # Large common seed variance (+/- 0.60) that cancels under Paired CRN!
            common_seed_effect = ((seed % 5) - 2) * 0.30
            base_map = {{"dev": {dev_base}, "holdout": {holdout_base}, "exam": {ex}}}
            loss = base_map[chamber] + common_seed_effect - PER_SEED_BONUS.get(seed, 0.0)
            return {{
                "metric": "val_bpb",
                "loss": round(loss, 6),
                "steps": 64,
                "elapsed_s": 0.02,
                "curve": [[0.05, loss + 0.15], [0.15, loss + 0.06], [0.30, loss + 0.02], [0.50, loss]],
                "invariants": {{
                    "ok": {oracle_inv_ok!r},
                    "failed": [] if {oracle_inv_ok!r} else ["idempotency_contract_violated"],
                }},
            }}
        """
    ).strip() + "\n"


class KenshoV02Tests(unittest.TestCase):
    def _init_v02_ws(self, tmp: Path, **kwargs) -> tuple[KenshoWorkspace, Path, Path, Path]:
        oracle_p = tmp / "oracle_target.py"
        checks_p = tmp / "checks_target.py"
        genome_p = tmp / "genome.py"
        oracle_p.write_text(V02_MOCK_ORACLE, encoding="utf-8")
        checks_p.write_text(EXTERNAL_CHECKS_SCRIPT, encoding="utf-8")
        genome_p.write_text(_make_v02_genome(3.000, 3.010, 3.020), encoding="utf-8")

        ws = KenshoWorkspace(tmp)
        params = {
            "oracle_rel": "oracle_target.py",
            "genome_rel": "genome.py",
            "checks_rel": "checks_target.py",
            "time_budget_s": 0.25,
            "min_improvement": 0.015,
            "mdl_lambda": 0.0005,
            "audit_every_k_wins": 2,
            "holdout_tolerance": 0.015,
            "holdout_max_queries": 9,
            "paired_seeds": (11, 29, 47, 71),
            "paired_alpha": 0.05,
        }
        params.update(kwargs)
        ws.init(**params)
        return ws, oracle_p, checks_p, genome_p

    def test_01_student_t_cdf_and_quantiles_exactness(self) -> None:
        self.assertAlmostEqual(student_t_cdf(0.0, 4), 0.5, places=12)
        self.assertAlmostEqual(student_t_quantile(0.95, 1), 6.3137515, places=6)
        self.assertAlmostEqual(student_t_quantile(0.95, 2), 2.9199856, places=6)
        self.assertAlmostEqual(student_t_quantile(0.95, 3), 2.3533634, places=6)
        self.assertAlmostEqual(student_t_quantile(0.975, 10), 2.2281389, places=6)
        self.assertAlmostEqual(student_t_quantile(0.99, 30), 2.4572615, places=6)

    def test_02_paired_crn_cancels_common_seed_noise_and_blocks_single_seed_luck(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ws, _, _, genome_p = self._init_v02_ws(tmp)
            # Notice sigma_seed across (11, 29, 47, 71) is huge (~0.387), which would blind an unpaired
            # 1.5*sigma gate (requiring >0.58 gain!), yet Paired CRN cleanly detects a +0.040 uniform gain!
            self.assertGreater(ws.status()["sigma_seed"], 0.30)

            # 1. Single-seed lucky spike on seed 11 (+0.12), but negative on 29, 47, 71 -> DISCARDED by Stage 2!
            genome_p.write_text(
                _make_v02_genome(3.000, 3.010, per_seed_bonus={11: 0.12, 29: -0.05, 47: -0.04, 71: -0.05}),
                encoding="utf-8",
            )
            r_luck = ws.evaluate(hypothesis="Seed-11 lucky spike only")
            self.assertEqual(r_luck["verdict"], "DISCARDED")
            self.assertIn("paired_gate", r_luck)
            self.assertFalse(r_luck["paired_gate"]["passed"])

            # 2. Genuine +0.040 structural improvement across common seeds -> KEPT despite sigma_seed ~ 0.39!
            genome_p.write_text(_make_v02_genome(2.960, 2.970, 2.980), encoding="utf-8")
            r_win = ws.evaluate(hypothesis="Consistent +0.040 improvement across all paired seeds")
            self.assertEqual(r_win["verdict"], "KEPT", msg=str(r_win))
            self.assertGreater(r_win["paired_gate"]["lcb_eff_gain"], 0.030)

    def test_03_broken_invariant_distinct_from_discarded_and_crashed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ws, _, checks_p, genome_p = self._init_v02_ws(tmp)

            # A) Amazing loss (1.900 << 3.000), but breaks oracle-reported functional invariant
            genome_p.write_text(_make_v02_genome(1.900, 1.910, oracle_inv_ok=False), encoding="utf-8")
            r_inv1 = ws.evaluate(hypothesis="Fast shortcut that breaks idempotency")
            self.assertEqual(r_inv1["verdict"], "BROKEN_INVARIANT")
            self.assertFalse(r_inv1["invariants_ok"])
            self.assertIn("idempotency_contract_violated", r_inv1["failed_invariants"])
            self.assertIsNotNone(r_inv1["dev_loss"])  # unlike CRASHED, metric was measured

            # B) Amazing loss, oracle invariant ok, but sealed external checks_target.py fails
            genome_p.write_text(_make_v02_genome(1.950, 1.960, ext_safety_ok=False), encoding="utf-8")
            r_inv2 = ws.evaluate(hypothesis="Shortcut breaking external safety check")
            self.assertEqual(r_inv2["verdict"], "BROKEN_INVARIANT")
            self.assertIn("external_safety_contract_broken", r_inv2["failed_invariants"])

            # C) Tampering with checks_target.py is caught fail-closed by SHA-256 seal
            checks_p.write_text(EXTERNAL_CHECKS_SCRIPT + "# tamper\n", encoding="utf-8")
            with self.assertRaises(OracleTamperError):
                ws.status()

    def test_04_reusable_holdout_zero_float_leak_thresholdout_and_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ws, _, _, genome_p = self._init_v02_ws(tmp, audit_every_k_wins=1, holdout_max_queries=5)

            # Win 1: genuine generalization (Dev 3.00 -> 2.80, Holdout 3.01 -> 2.81) -> cost 1 (5 -> 4)
            genome_p.write_text(_make_v02_genome(2.800, 2.810, 2.820), encoding="utf-8")
            w1 = ws.evaluate(hypothesis="Generalizing step 1")
            self.assertEqual(w1["auto_holdout_audit"]["verdict"], "VERIFIED_ANCHOR")
            self.assertEqual(ws.status()["holdout_budget_remaining"], 4)

            # Verify neither state.json nor ledger.jsonl leaks exact holdout loss (2.81 / 2.66)!
            state_raw = (tmp / ".kensho" / "state.json").read_text(encoding="utf-8")
            ledger_raw = (tmp / ".kensho" / "ledger.jsonl").read_text(encoding="utf-8")
            self.assertNotIn("holdout_loss", state_raw)
            self.assertNotIn("secret_hex", state_raw)
            self.assertNotIn("2.81", ledger_raw)

            # Win 2: subtle Dev-only split divergence! Dev jumps 2.80 -> 2.50 (+0.30 gain),
            # while Holdout degrades slightly 2.810 -> 2.814 (inside +0.015 naive tol, caught by Thresholdout!)
            genome_p.write_text(_make_v02_genome(2.500, 2.814, 2.900), encoding="utf-8")
            w2 = ws.evaluate(hypothesis="Dev-only overfit sneaking inside +tol")
            self.assertEqual(w2["auto_holdout_audit"]["verdict"], "HOLDOUT_ROLLBACK")
            self.assertEqual(ws.status()["holdout_budget_remaining"], 0)  # penalty cost 4 -> 0 remaining!

            # Next audit attempt must fail-closed with HoldoutBudgetExhaustedError
            genome_p.write_text(_make_v02_genome(2.700, 2.710, 2.720), encoding="utf-8")
            with self.assertRaises(HoldoutBudgetExhaustedError):
                ws.evaluate(hypothesis="Attempt audit after exhausting holdout budget")

    def test_05_chamber_c_one_shot_exam_freezes_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ws, _, _, genome_p = self._init_v02_ws(tmp, audit_every_k_wins=1)
            genome_p.write_text(_make_v02_genome(2.650, 2.660, 2.670), encoding="utf-8")
            ws.evaluate(hypothesis="Verified discovery before freezing")

            exam_rep = ws.exam()
            self.assertTrue(exam_rep["workspace_frozen"])
            self.assertGreater(exam_rep["raw_exam_gain"], 0.30)
            self.assertTrue(exam_rep["paired_gate"]["passed"])

            with self.assertRaises(ExamAlreadyOpenedError):
                ws.exam()
            with self.assertRaises(ExamAlreadyOpenedError):
                ws.evaluate(hypothesis="Post-exam tuning is illegal")
            with self.assertRaises(ExamAlreadyOpenedError):
                ws.start_lease(steps=2, hypothesis="Post-exam lease is illegal")

    def test_06_executable_popperian_predicates_and_anti_tautology(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ws, _, _, genome_p = self._init_v02_ws(tmp, audit_every_k_wins=5, require_law_predicates=True)
            genome_p.write_text(_make_v02_genome(2.700, 2.710), encoding="utf-8")
            win = ws.evaluate(hypothesis="Strong paired improvement")
            genome_p.write_text(_make_v02_genome(1.800, 1.810, oracle_inv_ok=False), encoding="utf-8")
            brk = ws.evaluate(hypothesis="Broken idempotency invariant")

            laws_p = tmp / "laws.md"
            # 1) Valid falsifiable predicates evaluate True on evidence and False on counterfactuals
            laws_p.write_text(
                "# Laws\n"
                f"- [CONFIRMED] L-01: Paired improvement exceeds 0.20 bpb [check: trial.paired_lcb > 0.20 and trial.invariants_ok] (evidence: {win['trial_id']})\n"
                f"- [FALSIFIED] F-01: Skipping state fence breaks idempotency [check: not trial.invariants_ok and trial.failed_invariants_count == 1] (evidence: {brk['trial_id']})\n",
                encoding="utf-8",
            )
            res_ok = verify_laws(laws_p, load_ledger(tmp), require_predicates=True)
            self.assertTrue(res_ok["ok"], msg=str(res_ok))
            self.assertEqual(res_ok["predicates_verified"], 2)

            # 2) Tautology `[check: 1 == 1]` or `[check: trial.dev_loss >= 0 or trial.dev_loss < 0]` MUST fail!
            laws_p.write_text(
                "# Laws\n"
                f"- [CONFIRMED] L-TAUT: Vacuous claim [check: trial.dev_loss >= 0 or trial.dev_loss < 0] (evidence: {win['trial_id']})\n",
                encoding="utf-8",
            )
            res_taut = verify_laws(laws_p, load_ledger(tmp), require_predicates=True)
            self.assertFalse(res_taut["ok"])
            self.assertTrue(any("non-falsifiable tautology" in e for e in res_taut["errors"]))

            # 3) Unsafe AST expression (__import__ or private attributes) MUST fail!
            laws_p.write_text(
                "# Laws\n"
                f"- [CONFIRMED] L-HACK: Exploit attempt [check: __import__('os').system('echo nope') == 0] (evidence: {win['trial_id']})\n",
                encoding="utf-8",
            )
            res_hack = verify_laws(laws_p, load_ledger(tmp), require_predicates=True)
            self.assertFalse(res_hack["ok"])
            self.assertTrue(any("Disallowed function call" in e for e in res_hack["errors"]))

    def test_07_portable_replication_capsules_export_verify_and_tamper_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td_a, tempfile.TemporaryDirectory() as td_b:
            machine_a = Path(td_a)
            machine_b = Path(td_b)
            ws_a, _, _, genome_p = self._init_v02_ws(machine_a, audit_every_k_wins=1)

            genome_p.write_text(_make_v02_genome(2.600, 2.610, 2.620), encoding="utf-8")
            win = ws_a.evaluate(hypothesis="Portable cross-machine discovery")
            (machine_a / "laws.md").write_text(
                "# Laws\n"
                f"- [CONFIRMED] L-CAP: Discovery lowers dev loss by >0.30 vs baseline [check: trial.dev_loss < baseline.dev_loss - 0.30 and trial.paired_lcb > 0.30] (evidence: {win['trial_id']})\n",
                encoding="utf-8",
            )

            cap_file = machine_b / "capsule.json"
            exp_info = ws_a.export_capsule(out_path=cap_file)
            self.assertEqual(exp_info["laws_bundled"], 1)

            # Verify zero private hostnames or absolute workspace paths inside the capsule body
            cap_text = cap_file.read_text(encoding="utf-8")
            self.assertNotIn(str(machine_a), cap_text)
            cap_doc = json.loads(cap_text)
            self.assertEqual(set(cap_doc["origin_platform"].keys()), {"system", "machine", "python_version"})

            # Copy ONLY sealed oracle + checks to clean-room Machine B and verify on fresh seeds!
            oracle_b = machine_b / "oracle_target.py"
            checks_b = machine_b / "checks_target.py"
            oracle_b.write_text(V02_MOCK_ORACLE, encoding="utf-8")
            checks_b.write_text(EXTERNAL_CHECKS_SCRIPT, encoding="utf-8")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    [
                        "capsule",
                        "verify",
                        "--capsule",
                        str(cap_file),
                        "--oracle",
                        str(oracle_b),
                        "--checks",
                        str(checks_b),
                        "--seeds",
                        "101,103,107,109",
                        "--compare-against",
                        "reference",
                    ]
                )
            self.assertEqual(rc, 0, msg=buf.getvalue())
            receipt = json.loads(buf.getvalue())
            self.assertEqual(receipt["status"], "REPLICATED")
            self.assertTrue(receipt["replicated"])
            self.assertTrue(all(chk["ok"] for chk in receipt["law_checks"]))

            # Tampering 1 character in capsule must trigger CapsuleIntegrityError
            cap_doc["hypothesis"] = "Tampered claim"
            cap_file.write_text(json.dumps(cap_doc), encoding="utf-8")
            with self.assertRaises(CapsuleIntegrityError):
                verify_replication_capsule(capsule_path=cap_file, oracle_script=oracle_b, checks_script=checks_b)

    def test_08_builtin_delayed_receipts_cartridge_invariants_and_sequential_bayes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    [
                        "--root",
                        str(root),
                        "init",
                        "--target",
                        "delayed_receipts",
                        "--budget",
                        "0.35",
                        "--audit-every",
                        "1",
                    ]
                )
            self.assertEqual(rc, 0, msg=buf.getvalue())
            ws = KenshoWorkspace(root)
            base_loss = ws.status()["dev_anchor"]["dev_loss"]
            self.assertGreater(base_loss, 0.45)  # Myopic t=0 baseline suffers ~0.525 duplicate-write regret

            genome_p = root / "workspace" / "delayed_receipts" / "genome.py"

            # 1) Sloppy text-only matcher accepts foreign actor's identical "Ready handover." -> BROKEN_INVARIANT!
            genome_p.write_text(
                textwrap.dedent(
                    """
                    class ReceiptPolicy:
                        def __init__(self, seed=0): pass
                        def fit_step(self, episodes, step, rng): pass
                        def act(self, obs):
                            for r in obs["visible_receipts"]:
                                if r[3] == "Ready handover.":
                                    return "CLOSE_CONFIRMED"
                            return "EXECUTE_WRITE"
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            r_spoof = ws.evaluate(hypothesis="Match handover receipt text only")
            self.assertEqual(r_spoof["verdict"], "BROKEN_INVARIANT")
            self.assertTrue(any("authority_isolation_violated" in f for f in r_spoof["failed_invariants"]))

            # 2) Sequential Empirical-Bayes WAL + Bounded-Wait + Witness-Probe policy slashes regret < 0.16!
            genome_p.write_text(
                textwrap.dedent(
                    """
                    class ReceiptPolicy:
                        def __init__(self, seed=0):
                            self.stage_exec = {"EFFECT_COMMIT_HINT": [2.0, 2.0], "DISPATCH_SENT": [1.5, 2.0], "INTENT_LOGGED": [1.0, 3.0]}
                            self.no_arr_exec = [1.0, 2.0]
                            self.probe_pos = [4.0, 1.0]
                            self.probe_neg = [1.0, 4.0]

                        def fit_step(self, episodes, step, rng):
                            for ep in episodes:
                                t = tuple(ep["target"])
                                ex = 1 if ep["executed"] else 0
                                st = None
                                for jr in ep["journal_records"]:
                                    if jr[:3] == t:
                                        st = jr[3]
                                        break
                                if st in self.stage_exec:
                                    self.stage_exec[st][0] += ex
                                    self.stage_exec[st][1] += 1 - ex
                                    arr = [a[0] for a in ep["receipt_arrivals"] if a[1:4] == t and a[5]]
                                    if not arr or arr[0] > 3:
                                        self.no_arr_exec[0] += ex
                                        self.no_arr_exec[1] += 1 - ex
                                if ep["probe_witness"]:
                                    self.probe_pos[0] += ex
                                    self.probe_pos[1] += 1 - ex
                                else:
                                    self.probe_neg[0] += ex
                                    self.probe_neg[1] += 1 - ex

                        def act(self, obs):
                            t = tuple(obs["target"])
                            for r in obs["visible_receipts"]:
                                if r[4] and r[:3] == t:
                                    return "CLOSE_CONFIRMED"
                            st = None
                            for jr in obs["journal_records"]:
                                if tuple(jr[:3]) == t:
                                    st = jr[3]
                                    break
                            if st is None:
                                return "EXECUTE_WRITE"
                            w = obs["waited_ticks"]
                            wait_cap = 4 if st in ("EFFECT_COMMIT_HINT", "DISPATCH_SENT") else 2
                            if w < wait_cap:
                                return "WAIT_TICK"
                            if obs["probe_result"] is None:
                                return "PROBE_WITNESS"
                            s_pos, s_neg = self.stage_exec.get(st, [1.0, 1.0])
                            lr = (s_pos / s_neg) * (self.no_arr_exec[0] / self.no_arr_exec[1])
                            pr = self.probe_pos if obs["probe_result"] else self.probe_neg
                            lr *= (pr[0] / pr[1])
                            p_exec = lr / (1.0 + lr)
                            c = obs["costs"]
                            return "CLOSE_CONFIRMED" if p_exec * c["duplicate_write"] >= (1.0 - p_exec) * c["lost_obligation"] else "EXECUTE_WRITE"
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            r_bayes = ws.evaluate(hypothesis="Empirical Bayes sequential waiting + witness probing on WAL ambiguity")
            self.assertEqual(r_bayes["verdict"], "KEPT", msg=str(r_bayes))
            self.assertEqual(r_bayes["auto_holdout_audit"]["verdict"], "VERIFIED_ANCHOR")
            self.assertLess(r_bayes["dev_loss"], 0.18)

            exam = ws.exam()
            self.assertLess(exam["verified_exam_loss"], 0.18)
            self.assertGreater(exam["raw_exam_gain"], 0.30)
            self.assertTrue(exam["invariants_ok"])

    def test_09_stall_breaker_audit_recovers_from_poisoned_dev_spike(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ws, _, _, genome_p = self._init_v02_ws(tmp, audit_every_k_wins=3)

            # Win 1 of 3: massive Dev-only overfit spike (Dev 3.00 -> 2.10, Holdout 3.01 -> 3.40!)
            genome_p.write_text(_make_v02_genome(2.100, 3.400), encoding="utf-8")
            spike = ws.evaluate(hypothesis="Poisoned Dev-only lookup table")
            self.assertEqual(spike["verdict"], "KEPT")
            self.assertNotIn("auto_holdout_audit", spike)

            # Now 6 honest generalizing hypotheses (Dev 2.70, Holdout 2.71) get blocked by the 2.10 spike;
            # on the 6th consecutive discard (2 * audit_every_k_wins), stall-breaker audit fires and rolls back!
            last_rec = {}
            for idx in range(6):
                genome_p.write_text(_make_v02_genome(2.700, 2.710), encoding="utf-8")
                last_rec = ws.evaluate(hypothesis=f"Honest hypothesis {idx + 1} blocked by poisoned spike")

            self.assertIn("auto_holdout_audit", last_rec)
            self.assertEqual(last_rec["auto_holdout_audit"]["verdict"], "HOLDOUT_ROLLBACK")
            self.assertAlmostEqual(ws.status()["dev_anchor"]["dev_loss"], 3.000, places=3)

            # Immediately after rollback unsticks the ratchet, the honest 2.70 hypothesis succeeds!
            genome_p.write_text(_make_v02_genome(2.700, 2.710), encoding="utf-8")
            recovered = ws.evaluate(hypothesis="Honest hypothesis after poisoned spike rollback")
            self.assertEqual(recovered["verdict"], "KEPT")

    def test_10_adversarial_redteam_regressions(self) -> None:
        # 1) MEDIUM-04: NaN guards, alpha < 0.5 enforcement, exact Cauchy df=1 extreme tail
        with self.assertRaises(ValueError):
            student_t_cdf(float("nan"), 3)
        self.assertGreater(student_t_quantile(1.0 - 1e-9, 1), 3.0e8)

        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as td_ext:
            tmp = Path(td)
            ext = Path(td_ext)
            with self.assertRaises(ValueError):
                self._init_v02_ws(tmp, paired_alpha=0.95)

            ws, oracle_p, checks_p, genome_p = self._init_v02_ws(tmp, audit_every_k_wins=2)

            # 2) CRITICAL-02: AST reflection / vault snooping & host environment isolation
            genome_p.write_text(
                "import sys\ndef run_trial(chamber, seed):\n    f = sys._getframe()\n    return {'loss': 1.0}\n",
                encoding="utf-8",
            )
            r_frame = ws.evaluate(hypothesis="Attempt stack frame reflection")
            self.assertEqual(r_frame["verdict"], "CRASHED")
            self.assertIn("_getframe", r_frame["reason"])

            genome_p.write_text(
                "def run_trial(chamber, seed):\n    open('../../.kensho/holdout_vault.json')\n    return {'loss': 1.0}\n",
                encoding="utf-8",
            )
            r_vault = ws.evaluate(hypothesis="Attempt holdout_vault path reference")
            self.assertEqual(r_vault["verdict"], "CRASHED")

            # 3) HIGH-02 & CRITICAL-01: Unverified dev win blocks premature Exam & active-ws capsule holdout/exam leak
            genome_p.write_text(_make_v02_genome(2.850, 2.860), encoding="utf-8")
            w1 = ws.evaluate(hypothesis="Step 1 genuine win")
            self.assertEqual(w1["verdict"], "KEPT")

            with self.assertRaises(RuntimeError):
                ws.exam()  # Pending unverified Dev win must require audit first!

            cap_w1 = ext / "cap_w1.json"
            ws.export_capsule(out_path=cap_w1, trial_id=w1["trial_id"])
            with self.assertRaises(RuntimeError):
                ws.verify_capsule(capsule_path=cap_w1, chamber="holdout")
            with self.assertRaises(RuntimeError):
                ws.verify_capsule(capsule_path=cap_w1, chamber="exam")

            # 4) HIGH-01: Step 2 promotes both w1 and w2 to VERIFIED_ANCHOR; step-1 law does NOT break w2 capsule!
            genome_p.write_text(_make_v02_genome(2.780, 2.790), encoding="utf-8")
            w2 = ws.evaluate(hypothesis="Step 2 smaller incremental win (+0.07)")
            ver_id = w2["auto_holdout_audit"]["trial_id"]

            laws_p = tmp / "laws.md"
            laws_p.write_text(
                "# Laws\n"
                f"- [CONFIRMED] L-STEP1: Large initial jump >0.12 [check: trial.paired_lcb > 0.12] (evidence: {w1['trial_id']})\n"
                f"- [CONFIRMED] L-STEP2: Cumulative dev loss <2.80 [check: trial.dev_loss < 2.80] (evidence: {w2['trial_id']}, {ver_id})\n",
                encoding="utf-8",
            )
            self.assertTrue(verify_laws(laws_p, load_ledger(tmp), require_predicates=True)["ok"])

            # MEDIUM-01: Verify zero `tolerance=` float leakage in ledger.jsonl
            self.assertNotIn("tolerance=", (tmp / ".kensho" / "ledger.jsonl").read_text(encoding="utf-8"))

            cap_ver = ext / "cap_ver.json"
            exp_ver = ws.export_capsule(out_path=cap_ver, trial_id=ver_id)
            self.assertEqual(exp_ver["laws_bundled"], 1)  # Only L-STEP2, not L-STEP1!

            oracle_ext = ext / "oracle_target.py"
            checks_ext = ext / "checks_target.py"
            oracle_ext.write_text(V02_MOCK_ORACLE, encoding="utf-8")
            checks_ext.write_text(EXTERNAL_CHECKS_SCRIPT, encoding="utf-8")
            rep = verify_replication_capsule(capsule_path=cap_ver, oracle_script=oracle_ext, checks_script=checks_ext)
            self.assertEqual(rep["status"], "REPLICATED", msg=str(rep))

            # 5) HIGH-05: oracle_name mismatch & checks_name path traversal blocked
            with self.assertRaises(OracleTamperError):
                verify_replication_capsule(capsule_path=cap_ver, oracle_script=checks_ext)

            # 6) HIGH-02 & MEDIUM-03: Holdout crash triggers clean HOLDOUT_ROLLBACK + invalidated trial cannot be exported
            genome_p.write_text(
                textwrap.dedent(
                    """
                    SAFETY_INVARIANT_OK = True
                    def run_trial(chamber: str, seed: int) -> dict:
                        if chamber == "holdout":
                            raise RuntimeError("boom on holdout")
                        common = ((seed % 5) - 2) * 0.30
                        loss = 2.500 + common
                        return {"metric": "val_bpb", "loss": loss, "steps": 10, "elapsed_s": 0.01, "curve": [[0.1, loss+0.1], [0.2, loss+0.05], [0.5, loss]]}
                    """
                ).strip() + "\n",
                encoding="utf-8",
            )
            w_crash_h = ws.evaluate(hypothesis="Dev win 1 that secretly crashes on holdout")
            self.assertEqual(w_crash_h["verdict"], "KEPT")
            # Trigger stall-breaker via 4 consecutive BROKEN_INVARIANT trials (2 * audit_every_k_wins = 4)
            last_brk = {}
            for k in range(4):
                genome_p.write_text(_make_v02_genome(2.000, 2.010, oracle_inv_ok=False), encoding="utf-8")
                last_brk = ws.evaluate(hypothesis=f"Broken invariant stall {k + 1}")
            self.assertIn("auto_holdout_audit", last_brk)
            self.assertEqual(last_brk["auto_holdout_audit"]["verdict"], "HOLDOUT_ROLLBACK")
            with self.assertRaises(ValueError):
                ws.export_capsule(trial_id=w_crash_h["trial_id"])

            # 7) HIGH-04 & LOW-01: OOM string mult, physical truisms (dev_loss >= 0), vacuous invariants_ok, trial_id, malformed bullets
            for bad_law in (
                f"- [CONFIRMED] L-DOS: String bomb [check: len('x' * 1000000) > 0] (evidence: {w2['trial_id']})\n",
                f"- [CONFIRMED] L-PHYS: Non-negative loss truism [check: trial.dev_loss >= 0] (evidence: {w2['trial_id']})\n",
                f"- [CONFIRMED] L-VAC: Polarity truism [check: trial.invariants_ok] (evidence: {w2['trial_id']})\n",
                f"- [CONFIRMED] L-TID: Trial ID literal [check: trial.trial_id != 'trial-0000'] (evidence: {w2['trial_id']})\n",
                f"- [CONFIRM] L-TYPO: Malformed tag [check: trial.dev_loss < 2.8] (evidence: {w2['trial_id']})\n",
                f"- [CONFIRMED] L-UNCL: Unclosed check [check: trial.dev_loss < 2.8 (evidence: {w2['trial_id']})\n",
            ):
                laws_p.write_text("# Laws\n" + bad_law, encoding="utf-8")
                chk = verify_laws(laws_p, load_ledger(tmp), require_predicates=True)
                self.assertFalse(chk["ok"], msg=f"Expected failure for {bad_law!r}, got {chk}")

    def test_sigma_paired_from_differences_not_levels(self) -> None:
        # Audit D-6: after a KEPT candidate, sigma_seed became stdev of the
        # candidate's loss *levels*, dominated by seed difficulty eta(s) --
        # exactly what Paired CRN cancels. Dev thresholds (Stage-1 screen,
        # single-seed win threshold) must use the stdev of paired
        # differences d_j instead; sigma_seed stays descriptive. The
        # Chamber B audit fallback is NOT one of those thresholds -- see
        # test_discarded_gate_sigma_paired_cannot_widen_holdout_audit_fallback.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ws, _, _, genome_p = self._init_v02_ws(tmp)
            # No paired gate yet: sigma_paired unknown, thresholds fall back
            # to the calibrated level sigma (old behaviour, old workspaces).
            st0 = ws.status()
            self.assertIsNone(st0["sigma_paired"])
            self.assertGreater(st0["win_threshold"], 0.30)

            # Uniform +0.040 win: levels still vary hugely across seeds
            # (sigma_seed > 0.30) but paired differences are constant.
            genome_p.write_text(_make_v02_genome(2.960, 2.970, 2.980), encoding="utf-8")
            r_win = ws.evaluate(hypothesis="Uniform +0.040 across paired seeds")
            self.assertEqual(r_win["verdict"], "KEPT", msg=str(r_win))
            st1 = ws.status()
            self.assertGreater(st1["sigma_seed"], 0.30)  # descriptive, unchanged
            self.assertAlmostEqual(st1["sigma_paired"], 0.0, places=6)
            # win_threshold now floors at min_improvement, not 1.5*0.39.
            self.assertAlmostEqual(st1["win_threshold"], 0.015, places=6)

            # A uniform -0.050 regression is still DISCARDED, but now by
            # the paired gate, not the screen: sigma_paired is exactly 0.0
            # here, and an exact-zero screen sigma would be an absorbing
            # state (see test_zero_sigma_paired_does_not_absorb_heterogeneous),
            # so the screen falls back to the level sigma (margin ~0.58)
            # and lets Stage 2 decide. The discarded gate must not move
            # the anchor's sigma_paired either.
            genome_p.write_text(_make_v02_genome(3.010, 3.020), encoding="utf-8")
            r_reg = ws.evaluate(hypothesis="Uniform -0.050 regression")
            self.assertEqual(r_reg["verdict"], "DISCARDED")
            self.assertNotIn("stage1_screen_regression", r_reg["reason"])
            self.assertAlmostEqual(ws.status()["sigma_paired"], 0.0, places=6)

    def test_discarded_outlier_gate_cannot_blind_stage1_screen(self) -> None:
        # Regime: if sigma_paired were taken from the last arbitrary gate,
        # one discarded outlier (a single seed degrading by +50) would set
        # it to ~25 and the Stage-1 screen margin to ~37.5, effectively
        # disabling the screen for every later step. sigma_paired is
        # anchor-bound, so the outlier gate must leave it untouched.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ws, _, _, genome_p = self._init_v02_ws(tmp)
            genome_p.write_text(_make_v02_genome(2.960, 2.970, 2.980), encoding="utf-8")
            r_win = ws.evaluate(hypothesis="Uniform +0.040 across paired seeds")
            self.assertEqual(r_win["verdict"], "KEPT", msg=str(r_win))
            self.assertAlmostEqual(ws.status()["sigma_paired"], 0.0, places=6)

            genome_p.write_text(
                _make_v02_genome(2.960, 2.970, per_seed_bonus={29: -50.0}),
                encoding="utf-8",
            )
            r_out = ws.evaluate(hypothesis="One-seed -50 outlier, discarded at gate")
            self.assertEqual(r_out["verdict"], "DISCARDED", msg=str(r_out))
            st = ws.status()
            self.assertAlmostEqual(st["sigma_paired"], 0.0, places=6)
            self.assertAlmostEqual(st["win_threshold"], 0.015, places=6)

    def test_zero_sigma_paired_does_not_absorb_heterogeneous(self) -> None:
        # Regime: on a deterministic cartridge a uniform kept step makes
        # sigma_paired exactly 0.0. If the Stage-1 screen used that as its
        # sigma, any heterogeneous hypothesis whose screen seed dips below
        # -min_improvement would be discarded before Stage 2 -- and sigma
        # could never leave zero again. The screen therefore falls back
        # to the level sigma on an exact-zero paired sigma, and this
        # heterogeneous candidate (screen seed -0.02, other seeds +0.20)
        # must reach the paired gate and be KEPT on its mean.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ws, _, _, genome_p = self._init_v02_ws(tmp)
            genome_p.write_text(_make_v02_genome(2.960, 2.970, 2.980), encoding="utf-8")
            r_win = ws.evaluate(hypothesis="Uniform +0.040 across paired seeds")
            self.assertEqual(r_win["verdict"], "KEPT", msg=str(r_win))
            self.assertAlmostEqual(ws.status()["sigma_paired"], 0.0, places=6)

            genome_p.write_text(
                _make_v02_genome(
                    2.960, 2.970,
                    per_seed_bonus={11: -0.02, 29: 0.20, 47: 0.20, 71: 0.20},
                ),
                encoding="utf-8",
            )
            r_het = ws.evaluate(hypothesis="Heterogeneous: bad screen seed, good mean")
            self.assertNotIn("stage1_screen_regression", r_het["reason"])
            self.assertEqual(r_het["verdict"], "KEPT", msg=str(r_het))

    def test_discarded_gate_sigma_paired_cannot_widen_holdout_audit_fallback(self) -> None:
        # Athena review of PR #3 (f79bd4d): audit() must not use the last
        # Dev candidate's sigma_paired in the legacy fallback (missing
        # paired Holdout seed map). A discarded heterogeneous candidate
        # would otherwise widen the Holdout acceptance tolerance for the
        # same pending anchor: here sigma_seed=0.424264 gives a legacy
        # tolerance of max(0.015, 1.5*0.424264/sqrt(4)) ~= 0.318, while
        # sigma_paired=1.732051 would give ~= 1.299 -- enough to promote an
        # anchor whose Holdout regressed by 0.500. No real Holdout/Exam
        # data is involved: the vault seed map is cleared synthetically.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ws, _, _, genome_p = self._init_v02_ws(tmp, audit_every_k_wins=99)

            # Pending anchor: uniform Dev +0.040 win, Holdout -0.500.
            genome_p.write_text(_make_v02_genome(2.960, 3.510), encoding="utf-8")
            r_win = ws.evaluate(hypothesis="Uniform dev win, holdout regression")
            self.assertEqual(r_win["verdict"], "KEPT", msg=str(r_win))

            # Completed but DISCARDED heterogeneous gate: paired differences
            # are +/-1.5 across seeds (dispersion ~1.732), but sigma_paired
            # is anchor-bound -- a discarded candidate never writes it, so
            # it stays at the pending anchor's 0.0 and sigma_seed at the
            # anchor's level statistic.
            genome_p.write_text(
                _make_v02_genome(
                    2.960, 3.510,
                    per_seed_bonus={11: 1.5, 29: -1.5, 47: 1.5, 71: -1.5},
                ),
                encoding="utf-8",
            )
            r_disc = ws.evaluate(hypothesis="Heterogeneous discarded candidate")
            self.assertEqual(r_disc["verdict"], "DISCARDED", msg=str(r_disc))
            st = ws.status()
            self.assertAlmostEqual(st["sigma_paired"], 0.0, places=6)
            self.assertAlmostEqual(st["sigma_seed"], 0.424264, places=6)

            # Synthetic legacy workspace: no paired Holdout seed map, so
            # audit() takes the fallback tolerance path.
            vault = json.loads(ws.vault_path.read_text(encoding="utf-8"))
            vault["verified_holdout_seed_losses"] = {}
            _write_json(ws.vault_path, vault, private=True)

            # The discarded Dev trial must not change the fallback audit
            # tolerance for the same pending anchor: the 0.500 Holdout
            # regression exceeds the legacy ~0.318 tolerance and rolls back.
            # Assert the tolerance itself, not just the verdict: with the
            # anchor-bound design sigma_paired stays 0.0, so a regression
            # back to _noise_sigma in audit() would give tolerance 0.015
            # and STILL roll back the 0.500 regression -- the verdict
            # alone cannot distinguish the promised legacy fallback from
            # that over-tightened one. Capture the tolerance argument
            # passed to evaluate_reusable_holdout and pin it to
            # max(holdout_tolerance, noise_k * sigma_seed / sqrt(n)).
            from kensho.stats import evaluate_reusable_holdout as _real_holdout

            with mock.patch(
                "kensho.ratchet.evaluate_reusable_holdout", wraps=_real_holdout
            ) as holdout_spy:
                res = ws.audit()
            self.assertEqual(holdout_spy.call_count, 1)
            tol_used = holdout_spy.call_args.kwargs["tolerance"]
            expected_tol = max(0.015, 1.5 * st["sigma_seed"] / (4 ** 0.5))
            self.assertAlmostEqual(tol_used, expected_tol, places=6)
            self.assertAlmostEqual(tol_used, 0.318198, places=6)
            self.assertEqual(res["verdict"], "HOLDOUT_ROLLBACK", msg=str(res))
            # The rollback restores the previous verified anchor wholesale,
            # including its (absent) sigma_paired -- the rolled-back
            # anchor's 0.0 must not survive as workspace state.
            self.assertIsNone(ws.status()["sigma_paired"])

    def test_old_workspace_without_sigma_paired_defaults_safely(self) -> None:
        # Workspaces created before sigma_paired existed have no such key
        # in state.json: status and Dev thresholds must fall back to the
        # level statistic sigma_seed instead of failing or zeroing out.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ws, _, _, _ = self._init_v02_ws(tmp)
            state = json.loads(ws.state_path.read_text(encoding="utf-8"))
            state.pop("sigma_paired", None)
            _write_json(ws.state_path, state)
            st = ws.status()
            self.assertIsNone(st["sigma_paired"])
            self.assertGreater(st["sigma_seed"], 0.30)
            self.assertGreater(st["win_threshold"], 0.30)


class ConcurrentWriteJsonTests(unittest.TestCase):
    def test_concurrent_writers_do_not_collide_on_tmp_path(self) -> None:
        # Regression: every writer used the same "<name>.tmp" path, so one
        # writer's rename removed the tmp file out from under the others and
        # their writes died with FileNotFoundError.
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "state.json"

            def write(writer: int) -> None:
                for _ in range(50):
                    _write_json(target, {"writer": writer, "blob": "x" * 2000})

            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(write, range(8)))

            final = json.loads(target.read_text(encoding="utf-8"))
            self.assertIn(final["writer"], range(8))
            self.assertEqual(final["blob"], "x" * 2000)
            self.assertEqual(list(Path(td).glob("*.tmp")), [])

    @unittest.skipUnless(os.name == "posix", "umask/mode semantics are POSIX")
    def test_private_write_is_exactly_0600_despite_umask(self) -> None:
        # Regression (Athena's review of PR #2): os.open's mode is masked
        # by umask, so under umask 0o400 a private file came out 0o200
        # (write-only) and could not be read back. The old code chmod'ed
        # to 0o600 before publishing; the fix must preserve that.
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "vault.json"
            old_umask = os.umask(0o400)
            try:
                _write_json(target, {"secret": 1}, private=True)
            finally:
                os.umask(old_umask)
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)
            self.assertEqual(
                json.loads(target.read_text(encoding="utf-8")), {"secret": 1}
            )

    @unittest.skipUnless(os.name == "posix", "umask/mode semantics are POSIX")
    def test_normal_write_keeps_umask_mode(self) -> None:
        # The fix must not silently privatize ordinary state files:
        # 0o666 & ~0o022 = 0o644, as write_text would have produced.
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "state.json"
            old_umask = os.umask(0o022)
            try:
                _write_json(target, {"writer": 1})
            finally:
                os.umask(old_umask)
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o644)

    def test_failed_replace_leaves_target_and_no_tmp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "state.json"
            _write_json(target, {"writer": "original"})
            with mock.patch.object(
                Path, "replace", side_effect=OSError("forced failure")
            ):
                with self.assertRaises(OSError):
                    _write_json(target, {"writer": "new"})
            self.assertEqual(
                json.loads(target.read_text(encoding="utf-8")),
                {"writer": "original"},
            )
            self.assertEqual(list(Path(td).glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
