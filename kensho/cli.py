"""Command-line interface for Kensho v0.2.0 autonomous research loops."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

from .capsules import (
    CapsuleIntegrityError,
    enforce_workspace_chamber_lock,
    verify_replication_capsule,
)
from .laws import verify_laws
from .oracle import OracleTamperError
from .ratchet import KenshoWorkspace, load_ledger


def _parse_seeds_arg(raw: str | None) -> tuple[int, ...] | None:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() in ("none", "off", "single"):
        return None
    vals = tuple(int(x.strip()) for x in cleaned.split(",") if x.strip())
    return vals if vals else None


def _copy_builtin_target(repo_root: Path, target_name: str, dest_root: Path) -> tuple[str, str, str | None]:
    candidates = [repo_root / "targets" / target_name, dest_root / "targets" / target_name]
    builtin = next((c for c in candidates if c.is_dir()), None)
    if builtin is None:
        raise FileNotFoundError(
            f"Unknown built-in target '{target_name}' (looked in {', '.join(str(c) for c in candidates)})"
        )
    work_dir = dest_root / "workspace" / target_name
    work_dir.mkdir(parents=True, exist_ok=True)
    for item in builtin.iterdir():
        if item.is_file():
            shutil.copyfile(item, work_dir / item.name)
    oracle_rel = str((work_dir / "oracle_target.py").relative_to(dest_root))
    genome_rel = str((work_dir / "genome.py").relative_to(dest_root))
    checks_p = work_dir / "checks_target.py"
    checks_rel = str(checks_p.relative_to(dest_root)) if checks_p.is_file() else None
    return oracle_rel, genome_rel, checks_rel


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="kensho",
        description="Kensho (検証 / 見性) v0.2.0 — Falsification-driven autonomous research loop.",
    )
    p.add_argument("--root", type=Path, default=Path.cwd(), help="Workspace root directory")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize and seal a Kensho research workspace")
    p_init.add_argument(
        "--target",
        help="Built-in target cartridge name (e.g. symbolic_compression, delayed_receipts, neural_sequence)",
    )
    p_init.add_argument("--oracle", help="Relative path to read-only oracle script")
    p_init.add_argument("--genome", help="Relative path to mutable genome script")
    p_init.add_argument("--checks", default=None, help="Optional relative path to sealed functional checks script")
    p_init.add_argument("--budget", type=float, default=2.5, help="Fixed wall-clock time budget per run (seconds)")
    p_init.add_argument("--min-improvement", type=float, default=0.002, help="Minimum effective loss improvement")
    p_init.add_argument("--mdl-lambda", type=float, default=0.00015, help="AST complexity penalty per extra node")
    p_init.add_argument("--audit-every", type=int, default=3, help="Run Chamber B holdout audit every K dev wins")
    p_init.add_argument(
        "--paired-seeds",
        default="11,29,47",
        help="Comma-separated common seeds for Two-Stage Paired CRN gate (or 'none' for single-seed mode)",
    )
    p_init.add_argument("--paired-alpha", type=float, default=0.05, help="One-sided Student-t significance alpha")
    p_init.add_argument("--holdout-budget", type=int, default=32, help="Reusable Holdout (Thresholdout) query budget")
    p_init.add_argument(
        "--require-law-predicates",
        action="store_true",
        help="Require every law in laws.md to carry an executable [check: <expr>] predicate",
    )
    p_init.add_argument("--git-commits", action="store_true", help="Auto-commit accepted genomes to Git")

    p_cal = sub.add_parser("calibrate", help="Measure multi-seed noise floor sigma_seed on the current anchor")
    p_cal.add_argument("--seeds", default="11,29,47", help="Comma-separated integer seeds")

    p_eval = sub.add_parser("eval", help="Evaluate current genome against sealed Dev oracle and ratchet")
    p_eval.add_argument("--hypothesis", required=True, help="Explicit falsifiable hypothesis for this change")
    p_eval.add_argument("--seed", type=int, default=None, help="Optional evaluation seed (single-seed mode)")

    p_lease = sub.add_parser("lease", help="Manage multi-step valley-crossing leases")
    lease_sub = p_lease.add_subparsers(dest="lease_cmd", required=True)
    p_ls_start = lease_sub.add_parser("start", help="Open a 2-3 step valley-crossing lease")
    p_ls_start.add_argument("--steps", type=int, default=2, help="Number of steps in lease (2..max_lease_steps)")
    p_ls_start.add_argument("--hypothesis", required=True, help="Multi-step structural hypothesis")
    p_ls_start.add_argument("--max-drop", type=float, default=None, help="Maximum tolerated loss increase in valley")
    p_ls_abort = lease_sub.add_parser("abort", help="Abort active lease and restore pre-valley anchor")
    p_ls_abort.add_argument("--reason", default="manual abort")

    sub.add_parser("audit", help="Trigger sealed Chamber B (Reusable Holdout / Thresholdout) audit")

    p_exam = sub.add_parser("exam", help="Open one-shot Chamber C (Blind Exam) and permanently freeze workspace")
    p_exam.add_argument("--seeds", default=None, help="Optional comma-separated exam seeds")
    p_exam.add_argument(
        "--allow-unverified",
        action="store_true",
        help="Evaluate last verified_anchor even if unverified Dev wins remain pending",
    )

    p_laws = sub.add_parser("verify-laws", help="Validate laws.md byte ceiling, citations, and Popperian predicates")
    p_laws.add_argument(
        "--require-predicates",
        action="store_true",
        help="Fail if any CONFIRMED or FALSIFIED law lacks an executable [check: <expr>] predicate",
    )

    p_cap = sub.add_parser("capsule", help="Export or verify portable cross-machine Replication Capsules")
    cap_sub = p_cap.add_subparsers(dest="capsule_cmd", required=True)
    p_cap_exp = cap_sub.add_parser("export", help="Export a Replication Capsule from workspace history")
    p_cap_exp.add_argument("--trial-id", default=None, help="Trial ID to export (default: verified anchor)")
    p_cap_exp.add_argument("--out", type=Path, default=None, help="Output JSON capsule path")
    p_cap_exp.add_argument(
        "--allow-unverified",
        action="store_true",
        help="Allow exporting an unverified Dev anchor before Chamber B audit",
    )

    p_cap_ver = cap_sub.add_parser("verify", help="Verify a Replication Capsule via live AB/BA Paired CRN")
    p_cap_ver.add_argument("--capsule", type=Path, required=True, help="Path to Replication Capsule JSON")
    p_cap_ver.add_argument("--oracle", type=Path, default=None, help="Standalone oracle script path (if outside ws)")
    p_cap_ver.add_argument("--checks", type=Path, default=None, help="Optional standalone checks script path")
    p_cap_ver.add_argument("--seeds", default=None, help="Optional comma-separated replication seeds")
    p_cap_ver.add_argument("--chamber", choices=("dev", "holdout", "exam"), default="dev")
    p_cap_ver.add_argument("--compare-against", choices=("parent", "reference"), default="parent")
    p_cap_ver.add_argument("--budget", type=float, default=None, help="Optional wall-clock budget override")

    sub.add_parser("status", help="Show workspace anchors, noise floor, holdout budget, exam lock, and theory status")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = args.root.resolve()
    ws = KenshoWorkspace(root)

    try:
        if args.cmd == "init":
            checks_rel = args.checks
            if args.target:
                pkg_root = Path(__file__).resolve().parents[1]
                oracle_rel, genome_rel, auto_checks = _copy_builtin_target(pkg_root, args.target, root)
                if checks_rel is None:
                    checks_rel = auto_checks
            elif args.oracle and args.genome:
                oracle_rel, genome_rel = args.oracle, args.genome
            else:
                parser.error("Provide either --target <name> or both --oracle and --genome")
            out = ws.init(
                oracle_rel=oracle_rel,
                genome_rel=genome_rel,
                checks_rel=checks_rel,
                time_budget_s=args.budget,
                min_improvement=args.min_improvement,
                mdl_lambda=args.mdl_lambda,
                audit_every_k_wins=args.audit_every,
                holdout_max_queries=args.holdout_budget,
                paired_seeds=_parse_seeds_arg(args.paired_seeds),
                paired_alpha=args.paired_alpha,
                require_law_predicates=args.require_law_predicates,
                git_commits=args.git_commits,
            )
            print(json.dumps(out, indent=2, ensure_ascii=False))
            return 0

        if args.cmd == "calibrate":
            seeds = _parse_seeds_arg(args.seeds)
            if not seeds or len(seeds) < 2:
                parser.error("--seeds must list at least 2 integer seeds")
            out = ws.calibrate(seeds=seeds)
            print(json.dumps(out, indent=2, ensure_ascii=False))
            return 0

        if args.cmd == "eval":
            out = ws.evaluate(hypothesis=args.hypothesis, seed=args.seed)
            print(json.dumps(out, indent=2, ensure_ascii=False))
            return 0

        if args.cmd == "lease":
            if args.lease_cmd == "start":
                out = ws.start_lease(steps=args.steps, hypothesis=args.hypothesis, max_valley_drop=args.max_drop)
            else:
                out = ws.abort_lease(reason=args.reason)
            print(json.dumps(out, indent=2, ensure_ascii=False))
            return 0

        if args.cmd == "audit":
            out = ws.audit()
            print(json.dumps(out, indent=2, ensure_ascii=False))
            return 0

        if args.cmd == "exam":
            out = ws.exam(seeds=_parse_seeds_arg(args.seeds), allow_unverified=bool(args.allow_unverified))
            print(json.dumps(out, indent=2, ensure_ascii=False))
            return 0

        if args.cmd == "verify-laws":
            req_pred = bool(args.require_predicates)
            if ws.config_path.is_file():
                cfg = json.loads(ws.config_path.read_text(encoding="utf-8"))
                req_pred = req_pred or bool(cfg.get("require_law_predicates", False))
            res = verify_laws(root / "laws.md", load_ledger(root), require_predicates=req_pred)
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0 if res["ok"] else 2

        if args.cmd == "capsule":
            if args.capsule_cmd == "export":
                out = ws.export_capsule(
                    out_path=args.out,
                    trial_id=args.trial_id,
                    allow_unverified=bool(args.allow_unverified),
                )
                print(json.dumps(out, indent=2, ensure_ascii=False))
                return 0
            seeds = _parse_seeds_arg(args.seeds)
            enforce_workspace_chamber_lock(args.chamber, root, Path.cwd())
            if args.oracle is not None:
                receipt = verify_replication_capsule(
                    capsule_path=args.capsule.resolve(),
                    oracle_script=args.oracle.resolve(),
                    checks_script=args.checks.resolve() if args.checks is not None else None,
                    seeds=seeds,
                    chamber=args.chamber,
                    compare_against=args.compare_against,
                    time_budget_s=args.budget,
                )
            else:
                receipt = ws.verify_capsule(
                    capsule_path=args.capsule.resolve(),
                    seeds=seeds,
                    chamber=args.chamber,
                    compare_against=args.compare_against,
                )
            print(json.dumps(receipt, indent=2, ensure_ascii=False))
            return 0 if receipt.get("replicated") else 4

        if args.cmd == "status":
            print(json.dumps(ws.status(), indent=2, ensure_ascii=False))
            return 0

    except (OracleTamperError, CapsuleIntegrityError) as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 3
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
