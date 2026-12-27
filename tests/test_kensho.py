"""Comprehensive test suite for Kensho falsification-driven autoresearch engine."""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import textwrap
import unittest

from kensho.cli import main as cli_main
from kensho.laws import verify_laws
from kensho.oracle import OracleTamperError, _build_isolated_env, compute_horizon_slope, measure_complexity
from kensho.ratchet import KenshoWorkspace, load_ledger


MOCK_ORACLE_SOURCE = '''#!/usr/bin/env python3
"""Deterministic synthetic oracle for unit-testing every ratchet invariant."""
from __future__ import annotations
import argparse, importlib.util, json, sys
from pathlib import Path

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genome", type=Path, required=True)
    ap.add_argument("--chamber", choices=("dev", "holdout"), required=True)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--budget-seconds", type=float, default=0.5)
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("g", str(args.genome))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.run_trial(chamber=args.chamber, seed=args.seed)
    print(json.dumps(out))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''


def _make_mock_genome(
    dev_loss: float,
    holdout_loss: float,
    *,
    curve: list[list[float]] | None = None,
    seed_jitter: float = 0.001,
    extra_code: str = "",
) -> str:
    c = curve if curve is not None else [[0.1, dev_loss + 0.12], [0.3, dev_loss + 0.05], [0.6, dev_loss + 0.01], [1.0, dev_loss]]
    return (
        textwrap.dedent(
            f"""
            def run_trial(chamber: str, seed: int) -> dict:
                jitter = ((seed % 7) - 3) * {seed_jitter}
                base = {dev_loss} if chamber == "dev" else {holdout_loss}
                return {{
                    "metric": "val_bpb",
                    "loss": round(base + jitter, 6),
                    "steps": 50,
                    "elapsed_s": 0.05,
                    "curve": {c!r},
                }}
            """
        ).strip()
        + "\n"
        + extra_code
        + "\n"
    )


class KenshoCoreTests(unittest.TestCase):
    def _setup_mock_workspace(self, tmp: Path, **init_kwargs) -> tuple[KenshoWorkspace, Path, Path]:
        oracle_p = tmp / "oracle_target.py"
        genome_p = tmp / "genome.py"
        oracle_p.write_text(MOCK_ORACLE_SOURCE, encoding="utf-8")
        genome_p.write_text(_make_mock_genome(3.000, 3.020), encoding="utf-8")
        ws = KenshoWorkspace(tmp)
        params = {
            "oracle_rel": "oracle_target.py",
            "genome_rel": "genome.py",
            "time_budget_s": 0.5,
            "min_improvement": 0.010,
            "mdl_lambda": 0.001,
            "audit_every_k_wins": 2,
            "holdout_tolerance": 0.015,
        }
        params.update(init_kwargs)
        ws.init(**params)
        return ws, oracle_p, genome_p

    def test_01_builtin_symbolic_target_init_and_calibrate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["--root", str(root), "init", "--target", "symbolic_compression", "--budget", "0.35"])
            self.assertEqual(rc, 0)
            ws = KenshoWorkspace(root)
            cal = ws.calibrate(seeds=(11, 29, 47))
            self.assertEqual(len(cal["losses"]), 3)
            self.assertGreater(cal["mean_loss"], 1.5)
            self.assertLess(cal["mean_loss"], 7.5)
            status = ws.status()
            self.assertTrue(status["calibrated"])
            # Agent-facing status must never leak exact sealed holdout_loss
            self.assertNotIn("holdout_loss", status["verified_anchor"])

    def test_02_oracle_tamper_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ws, oracle_p, _ = self._setup_mock_workspace(tmp)
            # Even appending a harmless comment violates the SHA-256 trust boundary
            oracle_p.write_text(MOCK_ORACLE_SOURCE + "# unauthorized edit\n", encoding="utf-8")
            with self.assertRaises(OracleTamperError):
                ws.evaluate(hypothesis="Attempt evaluation with modified oracle")
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = cli_main(["--root", str(tmp), "status"])
            self.assertEqual(rc, 3)

    def test_03_mdl_occam_gate_and_docstring_exemption(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ws, _, genome_p = self._setup_mock_workspace(
                tmp, min_improvement=0.010, mdl_lambda=0.002, seed=14
            )
            base_comp = measure_complexity(genome_p)
            documented = '"""Detailed scientific notes are free of AST penalty."""\n' + genome_p.read_text()
            genome_p.write_text(documented, encoding="utf-8")
            doc_comp = measure_complexity(genome_p)
            self.assertEqual(base_comp.ast_nodes, doc_comp.ast_nodes)

            # Raw improvement of 0.025 (> 0.010), but bloated by +30 dummy assignments (~90 AST nodes -> +0.180 penalty)
            bloat = "\n".join(f"_dummy_{i} = {i} * 2 + 1" for i in range(30))
            genome_p.write_text(_make_mock_genome(2.975, 2.990, seed_jitter=0.0, extra_code=bloat), encoding="utf-8")
            rec = ws.evaluate(hypothesis="Micro-gain achieved via massive code bloat", seed=14)
            self.assertEqual(rec["verdict"], "DISCARDED")
            self.assertIn("within_noise_or_mdl_bloat", rec["reason"])
            # Genome must be restored to clean baseline
            self.assertNotIn("_dummy_0", genome_p.read_text(encoding="utf-8"))

    def test_04_horizon_slope_rejects_diverging_tail(self) -> None:
        slope_pos, div_pos = compute_horizon_slope([(0.1, 4.0), (0.3, 3.5), (0.6, 3.2), (1.0, 3.0)])
        self.assertIsNotNone(slope_pos)
        self.assertGreater(slope_pos or 0.0, 0.0)
        self.assertFalse(div_pos)

        slope_neg, div_neg = compute_horizon_slope([(0.1, 2.4), (0.4, 2.5), (0.7, 2.7), (1.0, 2.85)])
        self.assertLess(slope_neg or 0.0, -0.015)
        self.assertTrue(div_neg)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ws, _, genome_p = self._setup_mock_workspace(tmp, seed=14)
            # Beats baseline 3.000 -> 2.850, but diverges steeply across the tail of the budget
            bad_curve = [[0.1, 2.40], [0.4, 2.55], [0.7, 2.70], [1.0, 2.85]]
            genome_p.write_text(_make_mock_genome(2.850, 2.860, curve=bad_curve, seed_jitter=0.0), encoding="utf-8")
            rec = ws.evaluate(hypothesis="Aggressive unregularized schedule", seed=14)
            self.assertEqual(rec["verdict"], "DISCARDED")
            self.assertIn("diverging_tail", rec["reason"])

    def test_05_valley_crossing_lease_merge_and_prune(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ws, _, genome_p = self._setup_mock_workspace(tmp, seed=14)

            # 1) Successful 2-step valley crossing: 3.000 -> 3.045 (in valley) -> 2.750 (merged!)
            ws.start_lease(steps=2, hypothesis="Two-step structural refactor", max_valley_drop=0.08)
            genome_p.write_text(_make_mock_genome(3.045, 3.050, seed_jitter=0.0), encoding="utf-8")
            r1 = ws.evaluate(hypothesis="Step 1: scaffold new representation", seed=14)
            self.assertEqual(r1["verdict"], "LEASE_STEP")
            self.assertIn("3.045", genome_p.read_text(encoding="utf-8"))

            genome_p.write_text(_make_mock_genome(2.750, 2.760, seed_jitter=0.0), encoding="utf-8")
            r2 = ws.evaluate(hypothesis="Step 2: calibrate interpolation weights", seed=14)
            self.assertEqual(r2["verdict"], "LEASE_MERGED")
            self.assertIsNone(ws.status()["active_lease"])
            self.assertAlmostEqual(ws.status()["dev_anchor"]["dev_loss"], 2.750, places=5)

            # 2) Failed 2-step lease gets pruned back to 2.750 without erasing ledger history
            ws.start_lease(steps=2, hypothesis="Speculative dead-end refactor", max_valley_drop=0.08)
            genome_p.write_text(_make_mock_genome(2.790, 2.800, seed_jitter=0.0), encoding="utf-8")
            r3 = ws.evaluate(hypothesis="Step 1: add auxiliary table", seed=14)
            self.assertEqual(r3["verdict"], "LEASE_STEP")

            genome_p.write_text(_make_mock_genome(2.760, 2.770, seed_jitter=0.0), encoding="utf-8")
            r4 = ws.evaluate(hypothesis="Step 2: still worse than 2.750 origin", seed=14)
            self.assertEqual(r4["verdict"], "LEASE_PRUNED")
            self.assertAlmostEqual(ws.status()["dev_anchor"]["dev_loss"], 2.750, places=5)
            self.assertIn("2.75", genome_p.read_text(encoding="utf-8"))
            self.assertEqual(len(load_ledger(tmp)), 5)  # BASELINE + 4 trials preserved

    def test_06_two_chamber_holdout_promotion_and_overfit_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ws, _, genome_p = self._setup_mock_workspace(tmp, audit_every_k_wins=2, seed=14)

            # Two genuine improvements that generalize to Holdout -> VERIFIED_ANCHOR
            genome_p.write_text(_make_mock_genome(2.800, 2.820, seed_jitter=0.0), encoding="utf-8")
            w1 = ws.evaluate(hypothesis="Genuine law 1", seed=14)
            self.assertEqual(w1["verdict"], "KEPT")

            genome_p.write_text(_make_mock_genome(2.600, 2.610, seed_jitter=0.0), encoding="utf-8")
            w2 = ws.evaluate(hypothesis="Genuine law 2", seed=14)
            self.assertEqual(w2["verdict"], "KEPT")
            self.assertEqual(w2["auto_holdout_audit"]["verdict"], "VERIFIED_ANCHOR")
            verified_id = w2["auto_holdout_audit"]["trial_id"]

            # Now two Dev-overfitting "wins" that secretly degrade Holdout (2.610 -> 2.950)
            genome_p.write_text(_make_mock_genome(2.500, 2.850, seed_jitter=0.0), encoding="utf-8")
            o1 = ws.evaluate(hypothesis="Overfit dev quirk A", seed=14)
            self.assertEqual(o1["verdict"], "KEPT")

            genome_p.write_text(_make_mock_genome(2.400, 2.950, seed_jitter=0.0), encoding="utf-8")
            o2 = ws.evaluate(hypothesis="Overfit dev quirk B", seed=14)
            self.assertEqual(o2["verdict"], "KEPT")
            self.assertEqual(o2["auto_holdout_audit"]["verdict"], "HOLDOUT_ROLLBACK")
            self.assertEqual(o2["auto_holdout_audit"]["restored_anchor"], verified_id)
            self.assertEqual(ws.status()["dev_anchor"]["dev_loss"], 2.600)
            self.assertIn("2.6", genome_p.read_text(encoding="utf-8"))

            # Verify `laws.md` rejects citing a rolled-back trial as CONFIRMED!
            laws_p = tmp / "laws.md"
            laws_p.write_text(
                f"# Laws\n- [CONFIRMED] L-BAD: Overfit rule (evidence: {o1['trial_id']})\n",
                encoding="utf-8",
            )
            chk_bad = verify_laws(laws_p, load_ledger(tmp))
            self.assertFalse(chk_bad["ok"])
            self.assertTrue(any("invalidated by holdout rollback" in e for e in chk_bad["errors"]))

            # Valid CONFIRMED + FALSIFIED citations pass cleanly
            rb_id = o2["auto_holdout_audit"]["trial_id"]
            laws_p.write_text(
                "# Laws\n"
                f"- [CONFIRMED] L-01: Structural smoothing generalizes across chambers (evidence: {w1['trial_id']}, {w2['trial_id']})\n"
                f"- [FALSIFIED] F-01: Dev-specific threshold tuning fails sealed holdout (evidence: {rb_id})\n",
                encoding="utf-8",
            )
            chk_good = verify_laws(laws_p, load_ledger(tmp))
            self.assertTrue(chk_good["ok"], msg=str(chk_good))
            self.assertEqual(chk_good["confirmed"], 1)
            self.assertEqual(chk_good["falsified"], 1)

    def test_07_syntax_crash_restores_anchor_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ws, _, genome_p = self._setup_mock_workspace(tmp, seed=14)
            genome_p.write_text("def broken_syntax(:\n    pass\n", encoding="utf-8")
            rec = ws.evaluate(hypothesis="Broken syntax mutation", seed=14)
            self.assertEqual(rec["verdict"], "CRASHED")
            self.assertIn("def run_trial", genome_p.read_text(encoding="utf-8"))

    def test_08_laws_ceiling_and_polarity_checks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ws, _, genome_p = self._setup_mock_workspace(tmp, seed=14)
            genome_p.write_text(_make_mock_genome(3.100, 3.120, seed_jitter=0.0), encoding="utf-8")
            bad_trial = ws.evaluate(hypothesis="Worse loss", seed=14)
            self.assertEqual(bad_trial["verdict"], "DISCARDED")

            laws_p = tmp / "laws.md"
            # Polarity mismatch: CONFIRMED citing DISCARDED trial
            laws_p.write_text(
                f"- [CONFIRMED] L-POL: Claiming win on rejected trial (evidence: {bad_trial['trial_id']})\n",
                encoding="utf-8",
            )
            chk_pol = verify_laws(laws_p, load_ledger(tmp))
            self.assertFalse(chk_pol["ok"])

            # Byte ceiling enforcement (> max_bytes)
            laws_p.write_text("# Huge\n" + ("x" * 17_000), encoding="utf-8")
            chk_big = verify_laws(laws_p, load_ledger(tmp))
            self.assertFalse(chk_big["ok"])
            self.assertTrue(any("exceeds memory ceiling" in e for e in chk_big["errors"]))

    def test_09_symbolic_oracle_enforces_proper_probability_simplex(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with contextlib.redirect_stdout(io.StringIO()):
                cli_main(["--root", str(root), "init", "--target", "symbolic_compression", "--budget", "0.25"])
            ws = KenshoWorkspace(root)
            genome_p = root / "workspace" / "symbolic_compression" / "genome.py"
            genome_p.write_text(
                "class BytePredictor:\n"
                "    def __init__(self, seed=0): pass\n"
                "    def fit_step(self, batch, step, rng): pass\n"
                "    def predict_probs(self, context): return [-1.0] * 256\n",
                encoding="utf-8",
            )
            rec = ws.evaluate(hypothesis="Cheat with negative probability weights")
            self.assertEqual(rec["verdict"], "CRASHED")
            self.assertIn("class BytePredictor", genome_p.read_text(encoding="utf-8"))
            self.assertNotIn("[-1.0]", genome_p.read_text(encoding="utf-8"))

    def test_10_oracle_child_env_excludes_injection_keys(self) -> None:
        """PYTHONPATH/LD_LIBRARY_PATH must not leak into the sealed oracle child.

        Regression: _SAFE_ENV_KEYS used to forward PYTHONPATH, LD_LIBRARY_PATH
        and DYLD_LIBRARY_PATH, so a hostile module placed on PYTHONPATH was
        imported by the oracle subprocess despite the oracle file being sealed.
        """
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws, _, _ = self._setup_mock_workspace(root)
            evil = root / "evil"
            evil.mkdir()
            marker = root / "evil_marker.txt"
            (evil / "json.py").write_text(
                "with open(%r, 'w') as _f:\n    _f.write('injected')\n" % str(marker)
                + "import importlib.util as _ilu, sys as _sys, sysconfig as _sc\n"
                + "_std = _sc.get_paths()['stdlib']\n"
                + "_spec = _ilu.spec_from_file_location('json', _std + '/json/__init__.py', submodule_search_locations=[_std + '/json'])\n"
                + "_mod = _ilu.module_from_spec(_spec); _sys.modules[__name__] = _mod; _spec.loader.exec_module(_mod)\n"
                + "globals().update(_mod.__dict__)\n",
                encoding="utf-8",
            )
            old = os.environ.get("PYTHONPATH")
            os.environ["PYTHONPATH"] = str(evil)
            try:
                rec = ws.evaluate(hypothesis="PYTHONPATH injection attempt")
            finally:
                if old is None:
                    os.environ.pop("PYTHONPATH", None)
                else:
                    os.environ["PYTHONPATH"] = old
            self.assertFalse(marker.exists(), "oracle child imported a module from PYTHONPATH")
            # The evaluation must have completed normally, not merely failed
            # silently: evaluate() converts a crashed child into a CRASHED
            # receipt, which would also leave the marker absent.
            self.assertEqual(rec["verdict"], "DISCARDED")
            self.assertIsNotNone(rec["dev_loss"])
            self.assertTrue(math.isfinite(rec["dev_loss"]))
            self.assertTrue(rec["invariants_ok"])

    def test_11_isolated_env_excludes_all_injection_keys(self) -> None:
        """All three loader/search-path keys are dropped by _build_isolated_env.

        Direct unit check: covers LD_LIBRARY_PATH and DYLD_LIBRARY_PATH
        without needing a platform-specific loader payload.
        """
        keys = ("PYTHONPATH", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")
        saved = {k: os.environ.get(k) for k in keys}
        for k in keys:
            os.environ[k] = "/tmp/kensho-must-not-leak"
        try:
            with tempfile.TemporaryDirectory() as td:
                env = _build_isolated_env(Path(td))
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        for k in keys:
            self.assertNotIn(k, env)



if __name__ == "__main__":
    unittest.main()
