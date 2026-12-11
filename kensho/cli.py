"""Command-line interface for Kensho autonomous research loops."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

from .laws import verify_laws
from .oracle import OracleTamperError
from .ratchet import KenshoWorkspace, load_ledger


def _copy_builtin_target(repo_root: Path, target_name: str, dest_root: Path) -> tuple[str, str]:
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
    return oracle_rel, genome_rel


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="kensho",
        description="Kensho (検証 / 見性) — Falsification-driven autonomous research loop.",
    )
    p.add_argument("--root", type=Path, default=Path.cwd(), help="Workspace root directory")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize and seal a Kensho research workspace")
    p_init.add_argument("--target", help="Built-in target cartridge name (e.g. symbolic_compression, neural_sequence)")
    p_init.add_argument("--oracle", help="Relative path to read-only oracle script")
    p_init.add_argument("--genome", help="Relative path to mutable genome script")
    p_init.add_argument("--budget", type=float, default=2.5, help="Fixed wall-clock time budget per run (seconds)")
    p_init.add_argument("--min-improvement", type=float, default=0.002, help="Minimum effective loss improvement")
    p_init.add_argument("--mdl-lambda", type=float, default=0.00015, help="AST complexity penalty per extra node")
    p_init.add_argument("--audit-every", type=int, default=3, help="Run sealed holdout audit every K dev wins")
    p_init.add_argument("--git-commits", action="store_true", help="Auto-commit accepted genomes to Git")

    p_cal = sub.add_parser("calibrate", help="Measure multi-seed noise floor sigma_seed on the current genome")
    p_cal.add_argument("--seeds", default="11,29,47", help="Comma-separated integer seeds")

    p_eval = sub.add_parser("eval", help="Evaluate current genome against sealed Dev oracle and ratchet")
    p_eval.add_argument("--hypothesis", required=True, help="Explicit falsifiable hypothesis for this change")
    p_eval.add_argument("--seed", type=int, default=None, help="Optional evaluation seed")

    p_lease = sub.add_parser("lease", help="Manage multi-step valley-crossing leases")
    lease_sub = p_lease.add_subparsers(dest="lease_cmd", required=True)
    p_ls_start = lease_sub.add_parser("start", help="Open a 2-3 step valley-crossing lease")
    p_ls_start.add_argument("--steps", type=int, default=2, help="Number of steps in lease (2..max_lease_steps)")
    p_ls_start.add_argument("--hypothesis", required=True, help="Multi-step structural hypothesis")
    p_ls_start.add_argument("--max-drop", type=float, default=None, help="Maximum tolerated loss increase in valley")
    p_ls_abort = lease_sub.add_parser("abort", help="Abort active lease and restore pre-valley anchor")
    p_ls_abort.add_argument("--reason", default="manual abort")

    sub.add_parser("audit", help="Trigger sealed Chamber B (Holdout) generalization audit")
    sub.add_parser("verify-laws", help="Validate laws.md byte ceiling and trial evidence citations")
    sub.add_parser("status", help="Show workspace anchors, noise floor, active lease, and theory status")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = args.root.resolve()
    ws = KenshoWorkspace(root)

    try:
        if args.cmd == "init":
            if args.target:
                pkg_root = Path(__file__).resolve().parents[1]
                oracle_rel, genome_rel = _copy_builtin_target(pkg_root, args.target, root)
            elif args.oracle and args.genome:
                oracle_rel, genome_rel = args.oracle, args.genome
            else:
                parser.error("Provide either --target <name> or both --oracle and --genome")
            out = ws.init(
                oracle_rel=oracle_rel,
                genome_rel=genome_rel,
                time_budget_s=args.budget,
                min_improvement=args.min_improvement,
                mdl_lambda=args.mdl_lambda,
                audit_every_k_wins=args.audit_every,
                git_commits=args.git_commits,
            )
            print(json.dumps(out, indent=2, ensure_ascii=False))
            return 0

        if args.cmd == "calibrate":
            seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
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

        if args.cmd == "verify-laws":
            res = verify_laws(root / "laws.md", load_ledger(root))
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0 if res["ok"] else 2

        if args.cmd == "status":
            print(json.dumps(ws.status(), indent=2, ensure_ascii=False))
            return 0

    except OracleTamperError as exc:
        print(json.dumps({"error": "OracleTamperError", "message": str(exc)}), file=sys.stderr)
        return 3
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
