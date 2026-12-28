"""Falsification-driven ratchet engine (v0.2.0):

- Two-stage Paired CRN (Common Random Numbers) sequential gate with `AB/BA` interleaving
- Explicit separation of `BROKEN_INVARIANT` vs `DISCARDED` (metric/noise/MDL) vs `CRASHED`
- MDL Occam AST penalty & Horizon-Slope divergence guard
- Valley-Crossing Leases with step-checkpoint preservation
- Chamber B: Reusable Holdout (`Thresholdout` + No-Creep Ceiling + Stall-Breaker + private query vault)
- Chamber C: One-shot post-freeze blind `Exam` (`kensho exam`)
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import shutil
import statistics
import subprocess
from typing import Any, Sequence

from .capsules import (
    enforce_workspace_chamber_lock,
    export_replication_capsule,
    verify_replication_capsule,
)
from .laws import DEFAULT_LAWS_TEMPLATE, verify_laws
from .oracle import (
    ChamberResult,
    GenomeExecutionError,
    OracleTamperError,
    calibrate_noise,
    measure_complexity,
    run_chamber,
    seal_files,
    sha256_file,
    verify_seal,
)
from .stats import evaluate_paired_crn_gate, evaluate_reusable_holdout, student_t_quantile

RESULTS_TSV_HEADER = (
    "trial_id\ttimestamp_utc\tverdict\tmetric\tdev_loss\teff_loss\tanchor_loss\t"
    "horizon_slope\tast_nodes\telapsed_s\tgenome_sha256\thypothesis\n"
)


class HoldoutBudgetExhaustedError(RuntimeError):
    """Raised when Chamber B reusable holdout query budget reaches zero."""


class ExamAlreadyOpenedError(RuntimeError):
    """Raised when attempting mutations after opening Chamber C (Exam) or opening Exam twice."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict[str, Any], *, private: bool = False) -> None:
    """Atomically replace ``path`` with ``data`` as JSON.

    Each writer gets its own temporary file in the destination directory, so
    concurrent writers cannot collide on a shared ``<name>.tmp`` path (one
    writer's ``replace`` used to remove the tmp file out from under the
    others, raising ``FileNotFoundError`` and losing their writes). The
    rename itself is atomic, so readers only ever see a complete document.

    This does not serialize read-modify-write cycles: two writers that both
    read the old state and write back their own version still race, with the
    last rename winning. Guarding that needs a workspace lock, which is a
    separate change.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    # O_EXCL with a random suffix: no two writers share a tmp path, and the
    # mode matches what write_text would have produced (0o666 & umask, or
    # 0o600 for private files) instead of mkstemp's unconditional 0o600.
    while True:
        tmp = path.parent / f"{path.name}.{secrets.token_hex(8)}.tmp"
        try:
            fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                         0o600 if private else 0o666)
            break
        except FileExistsError:
            continue
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            if private and hasattr(os, "fchmod"):
                # os.open's mode is masked by umask, which can strip even
                # owner read (umask 0o400 -> write-only 0o200 vault). The
                # tmp file was created with no group/other access; now pin
                # the exact owner read/write mode before publishing, as
                # the old chmod did.
                os.fchmod(f.fileno(), 0o600)
            f.write(payload)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_ledger(root: Path) -> list[dict[str, Any]]:
    ledger_path = root / ".kensho" / "ledger.jsonl"
    if not ledger_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _append_tsv(root: Path, rec: dict[str, Any]) -> None:
    tsv_path = root / "results.tsv"
    if not tsv_path.exists():
        tsv_path.write_text(RESULTS_TSV_HEADER, encoding="utf-8")
    slope_str = "" if rec.get("horizon_slope") is None else f"{rec['horizon_slope']:.5f}"
    dev_str = "" if rec.get("dev_loss") is None else f"{rec['dev_loss']:.6f}"
    eff_str = "" if rec.get("eff_loss") is None else f"{rec['eff_loss']:.6f}"
    anc_str = "" if rec.get("anchor_loss") is None else f"{rec['anchor_loss']:.6f}"
    hyp_clean = str(rec.get("hypothesis", "")).replace("\t", " ").replace("\n", " ").strip()
    row = (
        f"{rec['trial_id']}\t{rec['timestamp_utc']}\t{rec['verdict']}\t{rec.get('metric', 'val_bpb')}\t"
        f"{dev_str}\t{eff_str}\t{anc_str}\t{slope_str}\t{rec.get('ast_nodes', 0)}\t"
        f"{rec.get('elapsed_s', 0.0):.3f}\t{str(rec.get('genome_sha256', ''))[:12]}\t{hyp_clean}\n"
    )
    with tsv_path.open("a", encoding="utf-8") as f:
        f.write(row)


def _maybe_git_commit(root: Path, paths: list[str], message: str) -> str | None:
    if not (root / ".git").exists():
        return None
    try:
        subprocess.run(["git", "add", "--", *paths], cwd=str(root), check=True, capture_output=True, text=True)
        diff = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=str(root), capture_output=True)
        if diff.returncode == 0:
            return None
        subprocess.run(["git", "commit", "-m", message], cwd=str(root), check=True, capture_output=True, text=True)
        rev = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(root), check=True, capture_output=True, text=True
        )
        return rev.stdout.strip()
    except subprocess.SubprocessError:
        return None


class KenshoWorkspace:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.kdir = self.root / ".kensho"
        self.config_path = self.kdir / "config.json"
        self.seal_path = self.kdir / "seal.json"
        self.state_path = self.kdir / "state.json"
        self.vault_path = self.kdir / "holdout_vault.json"
        self.exam_receipt_path = self.kdir / "exam_receipt.json"
        self.ledger_path = self.kdir / "ledger.jsonl"
        self.snaps_dir = self.kdir / "snapshots"
        self.trial_snaps_dir = self.snaps_dir / "trials"

    def load_ledger(self) -> list[dict[str, Any]]:
        return load_ledger(self.root)

    def resolve_snapshot_source(self, *, trial_id: str, expected_sha256: str = "") -> str:
        candidates = [
            self.trial_snaps_dir / f"{trial_id}.py",
            self.snaps_dir / "verified_anchor.py",
            self.snaps_dir / "dev_anchor.py",
            self.snaps_dir / "baseline_anchor.py",
        ]
        for cand in candidates:
            if cand.is_file():
                if not expected_sha256 or sha256_file(cand) == expected_sha256:
                    return cand.read_text(encoding="utf-8")
        raise FileNotFoundError(
            f"No genome snapshot found for {trial_id} (expected sha256={expected_sha256[:16]})"
        )

    def _snapshot_kdir_hashes(self) -> dict[str, str]:
        """Record hashes of all `.kensho/` trust metadata before spawning a genome subprocess."""
        manifest: dict[str, str] = {}
        if not self.kdir.is_dir():
            return manifest
        for p in sorted(self.kdir.rglob("*")):
            if p.is_symlink():
                raise OracleTamperError(f"Unexpected symlink inside .kensho metadata: {p}")
            if p.is_file() and not p.name.endswith(".tmp"):
                rel = str(p.relative_to(self.kdir))
                manifest[rel] = sha256_file(p)
        return manifest

    def _verify_kdir_hashes(self, expected: dict[str, str]) -> None:
        actual = self._snapshot_kdir_hashes()
        if actual != expected:
            raise OracleTamperError(
                "Workspace .kensho/ metadata or holdout vault was modified during genome subprocess execution"
            )

    def _run_guarded_chamber(
        self,
        *,
        oracle_script: Path,
        genome_script: Path,
        chamber: str,
        seed: int,
        time_budget_s: float,
        checks_script: Path | None,
    ) -> ChamberResult:
        snap = self._snapshot_kdir_hashes()
        try:
            res = run_chamber(
                oracle_script=oracle_script,
                genome_script=genome_script,
                chamber=chamber,
                seed=seed,
                time_budget_s=time_budget_s,
                checks_script=checks_script,
            )
        finally:
            self._verify_kdir_hashes(snap)
        return res

    def require_initialized(self) -> tuple[dict[str, Any], dict[str, Any]]:
        if not self.config_path.is_file() or not self.state_path.is_file() or not self.seal_path.is_file():
            raise RuntimeError(f"Kensho workspace not initialized in {self.root}. Run `kensho init` first.")
        cfg = _read_json(self.config_path)
        state = _read_json(self.state_path)
        seals = _read_json(self.seal_path).get("files", {})
        verify_seal(self.root, seals)
        return cfg, state

    def _checks_path(self, cfg: dict[str, Any]) -> Path | None:
        rel = cfg.get("checks_rel")
        return (self.root / str(rel)) if rel else None

    def _load_or_migrate_vault(self, state: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
        if self.vault_path.is_file():
            return _read_json(self.vault_path)
        legacy_h = float(state.get("verified_anchor", {}).get("holdout_loss", 0.0))
        vault = {
            "schema": "kensho-holdout-vault/v2",
            "secret_hex": secrets.token_hex(32),
            "baseline_holdout_loss": legacy_h,
            "verified_holdout_loss": legacy_h,
            "verified_holdout_seed_losses": {},
            "best_verified_holdout_loss": legacy_h,
            "budget_total": int(cfg.get("holdout_max_queries", 32)),
            "budget_remaining": int(cfg.get("holdout_max_queries", 32)),
            "query_index": int(state.get("holdout_audits_count", 1)),
        }
        _write_json(self.vault_path, vault, private=True)
        return vault

    def _cleanup_lease_files(self) -> None:
        for fname in ("lease_origin.py", "lease_step.py"):
            fp = self.snaps_dir / fname
            if fp.exists():
                fp.unlink()

    def init(
        self,
        *,
        oracle_rel: str,
        genome_rel: str,
        checks_rel: str | None = None,
        sealed_files: list[str] | None = None,
        time_budget_s: float = 3.0,
        min_improvement: float = 0.002,
        noise_k: float = 1.5,
        mdl_lambda: float = 0.00015,
        audit_every_k_wins: int = 3,
        holdout_tolerance: float = 0.002,
        holdout_max_queries: int = 32,
        thresholdout_sigma: float = 0.001,
        paired_seeds: Sequence[int] | None = None,
        paired_alpha: float = 0.05,
        require_law_predicates: bool = False,
        max_lease_steps: int = 3,
        default_valley_drop: float = 0.08,
        require_non_diverging_tail: bool = True,
        git_commits: bool = False,
        seed: int = 11,
    ) -> dict[str, Any]:
        if not (0.0 < float(paired_alpha) < 0.5):
            raise ValueError(f"paired_alpha must lie strictly in (0, 0.5), got {paired_alpha}")
        if int(holdout_max_queries) < 1:
            raise ValueError(f"holdout_max_queries must be >= 1, got {holdout_max_queries}")

        oracle_p = self.root / oracle_rel
        genome_p = self.root / genome_rel
        if not oracle_p.is_file():
            raise FileNotFoundError(f"Oracle script not found: {oracle_rel}")
        if not genome_p.is_file():
            raise FileNotFoundError(f"Genome script not found: {genome_rel}")
        checks_p: Path | None = None
        if checks_rel:
            checks_p = self.root / checks_rel
            if not checks_p.is_file():
                raise FileNotFoundError(f"Checks script not found: {checks_rel}")

        p_seeds: list[int] = []
        if paired_seeds is not None and len(paired_seeds) > 0:
            p_seeds = list(dict.fromkeys(int(s) for s in paired_seeds))
            if len(p_seeds) < 2:
                raise ValueError("paired_seeds must contain at least 2 distinct integer seeds")
        primary_seed = p_seeds[0] if p_seeds else int(seed)

        to_seal = list(sealed_files or [oracle_rel])
        if oracle_rel not in to_seal:
            to_seal.append(oracle_rel)
        if checks_rel and checks_rel not in to_seal:
            to_seal.append(checks_rel)
        seals = seal_files(self.root, to_seal)

        cfg = {
            "schema": "kensho-config/v2",
            "oracle_rel": oracle_rel,
            "genome_rel": genome_rel,
            "checks_rel": checks_rel,
            "time_budget_s": float(time_budget_s),
            "min_improvement": float(min_improvement),
            "noise_k": float(noise_k),
            "mdl_lambda": float(mdl_lambda),
            "audit_every_k_wins": int(audit_every_k_wins),
            "holdout_tolerance": float(holdout_tolerance),
            "holdout_max_queries": int(holdout_max_queries),
            "thresholdout_sigma": float(thresholdout_sigma),
            "paired_seeds": p_seeds,
            "paired_alpha": float(paired_alpha),
            "require_law_predicates": bool(require_law_predicates),
            "max_lease_steps": int(max_lease_steps),
            "default_valley_drop": float(default_valley_drop),
            "require_non_diverging_tail": bool(require_non_diverging_tail),
            "git_commits": bool(git_commits),
            "default_seed": primary_seed,
        }
        if self.trial_snaps_dir.exists():
            shutil.rmtree(self.trial_snaps_dir)
        self.trial_snaps_dir.mkdir(parents=True, exist_ok=True)
        self._cleanup_lease_files()
        if self.exam_receipt_path.exists():
            self.exam_receipt_path.unlink()
        _write_json(self.config_path, cfg)
        _write_json(self.seal_path, {"schema": "kensho-seal/v1", "created_at": _utc_now(), "files": seals})

        laws_p = self.root / "laws.md"
        if not laws_p.exists():
            laws_p.write_text(DEFAULT_LAWS_TEMPLATE, encoding="utf-8")

        comp = measure_complexity(genome_p)
        eval_seeds = tuple(p_seeds) if p_seeds else (primary_seed,)

        dev_results: list[ChamberResult] = []
        for s in eval_seeds:
            r = self._run_guarded_chamber(
                oracle_script=oracle_p,
                genome_script=genome_p,
                chamber="dev",
                seed=s,
                time_budget_s=time_budget_s,
                checks_script=checks_p,
            )
            if not r.invariants_ok:
                raise RuntimeError(
                    f"Initial baseline genome violates functional invariants on seed {s}: "
                    f"{', '.join(r.failed_invariants)}"
                )
            dev_results.append(r)

        hold_losses: list[float] = []
        for s in eval_seeds:
            hr = self._run_guarded_chamber(
                oracle_script=oracle_p,
                genome_script=genome_p,
                chamber="holdout",
                seed=s,
                time_budget_s=time_budget_s,
                checks_script=checks_p,
            )
            if not hr.invariants_ok:
                raise RuntimeError(
                    f"Initial baseline genome violates functional invariants on holdout seed {s}: "
                    f"{', '.join(hr.failed_invariants)}"
                )
            hold_losses.append(hr.loss)

        dev_losses = [r.loss for r in dev_results]
        mean_dev_loss = statistics.mean(dev_losses)
        mean_hold_loss = statistics.mean(hold_losses)
        sigma_seed = round(statistics.stdev(dev_losses), 6) if len(dev_losses) >= 2 else 0.0
        slopes = [r.horizon_slope for r in dev_results if r.horizon_slope is not None]
        mean_slope = round(statistics.mean(slopes), 6) if slopes else None
        any_diverging = any(r.diverging_tail for r in dev_results)
        total_dev_elapsed = round(sum(r.elapsed_s for r in dev_results), 4)
        mean_steps = int(statistics.mean(r.steps for r in dev_results))
        seed_losses_map = {str(s): round(l, 6) for s, l in zip(eval_seeds, dev_losses)}

        g_hash = sha256_file(genome_p)
        trial_id = "trial-0000"
        shutil.copyfile(genome_p, self.snaps_dir / "baseline_anchor.py")
        shutil.copyfile(genome_p, self.snaps_dir / "dev_anchor.py")
        shutil.copyfile(genome_p, self.snaps_dir / "verified_anchor.py")
        shutil.copyfile(genome_p, self.trial_snaps_dir / f"{trial_id}.py")

        hold_seed_map = {str(s): round(hl, 6) for s, hl in zip(eval_seeds, hold_losses)}
        vault = {
            "schema": "kensho-holdout-vault/v2",
            "secret_hex": secrets.token_hex(32),
            "baseline_holdout_loss": round(mean_hold_loss, 6),
            "verified_holdout_loss": round(mean_hold_loss, 6),
            "verified_holdout_seed_losses": hold_seed_map,
            "best_verified_holdout_loss": round(mean_hold_loss, 6),
            "budget_total": int(holdout_max_queries),
            "budget_remaining": int(holdout_max_queries),
            "query_index": 0,
        }
        _write_json(self.vault_path, vault, private=True)

        anchor_obj = {
            "trial_id": trial_id,
            "dev_loss": round(mean_dev_loss, 6),
            "seed_losses": seed_losses_map,
            "sigma_seed": sigma_seed,
            "ast_nodes": comp.ast_nodes,
            "code_lines": comp.code_lines,
            "genome_sha256": g_hash,
            "horizon_slope": mean_slope,
        }
        state = {
            "schema": "kensho-state/v2",
            "next_trial_num": 1,
            "metric": dev_results[0].metric_name,
            "sigma_seed": sigma_seed,
            # Noise sigma of paired differences d_j; unknown until the
            # first completed Stage-2 gate measures it (see _noise_sigma).
            "sigma_paired": None,
            "calibrated": len(eval_seeds) >= 2,
            "dev_anchor": dict(anchor_obj),
            "verified_anchor": {
                "trial_id": trial_id,
                "dev_loss": round(mean_dev_loss, 6),
                "seed_losses": dict(seed_losses_map),
                "sigma_seed": sigma_seed,
                "ast_nodes": comp.ast_nodes,
                "code_lines": comp.code_lines,
                "genome_sha256": g_hash,
            },
            "dev_wins_since_audit": 0,
            "discards_since_win": 0,
            "pending_dev_win_trials": [],
            "holdout_audits_count": 1,
            "exam_opened": False,
            "lease": None,
        }
        _write_json(self.state_path, state)

        rec = {
            "trial_id": trial_id,
            "parent_trial_id": None,
            "timestamp_utc": _utc_now(),
            "verdict": "BASELINE",
            "metric": dev_results[0].metric_name,
            "dev_loss": round(mean_dev_loss, 6),
            "eff_loss": round(mean_dev_loss, 6),
            "anchor_loss": round(mean_dev_loss, 6),
            "horizon_slope": mean_slope,
            "diverging_tail": any_diverging,
            "invariants_ok": True,
            "failed_invariants": [],
            "ast_nodes": comp.ast_nodes,
            "code_lines": comp.code_lines,
            "steps": mean_steps,
            "elapsed_s": total_dev_elapsed,
            "genome_sha256": g_hash,
            "hypothesis": "Initial baseline anchor (sealed dev + private holdout vault)",
        }
        if self.ledger_path.exists():
            self.ledger_path.unlink()
        if (self.root / "results.tsv").exists():
            (self.root / "results.tsv").unlink()
        _append_jsonl(self.ledger_path, rec)
        _append_tsv(self.root, rec)
        return {"config": cfg, "baseline": rec}

    def calibrate(self, seeds: tuple[int, ...] = (11, 29, 47)) -> dict[str, Any]:
        cfg, state = self.require_initialized()
        if state.get("exam_opened"):
            raise ExamAlreadyOpenedError("Workspace is frozen after Chamber C (Exam).")
        anchor_snap = self.snaps_dir / "dev_anchor.py"
        target_genome = anchor_snap if anchor_snap.is_file() else (self.root / cfg["genome_rel"])
        snap = self._snapshot_kdir_hashes()
        try:
            cal = calibrate_noise(
                oracle_script=self.root / cfg["oracle_rel"],
                genome_script=target_genome,
                seeds=seeds,
                time_budget_s=cfg["time_budget_s"],
                checks_script=self._checks_path(cfg),
            )
        finally:
            self._verify_kdir_hashes(snap)
        state["sigma_seed"] = cal["sigma_seed"]
        state["calibrated"] = True
        state["dev_anchor"]["sigma_seed"] = cal["sigma_seed"]
        if state["verified_anchor"]["trial_id"] == state["dev_anchor"]["trial_id"]:
            state["verified_anchor"]["sigma_seed"] = cal["sigma_seed"]
        _write_json(self.state_path, state)
        return cal

    def start_lease(
        self,
        *,
        steps: int,
        hypothesis: str,
        max_valley_drop: float | None = None,
    ) -> dict[str, Any]:
        cfg, state = self.require_initialized()
        if state.get("exam_opened"):
            raise ExamAlreadyOpenedError("Cannot start a lease after Chamber C (Exam) has been opened.")
        if state.get("lease") is not None:
            raise RuntimeError("A valley-crossing lease is already active; finish or abort it first.")
        max_steps = int(cfg["max_lease_steps"])
        if not (2 <= steps <= max_steps):
            raise ValueError(f"Lease steps must be between 2 and {max_steps}")
        drop = float(max_valley_drop if max_valley_drop is not None else cfg["default_valley_drop"])
        self._cleanup_lease_files()
        shutil.copyfile(self.snaps_dir / "dev_anchor.py", self.snaps_dir / "lease_origin.py")
        lease = {
            "hypothesis": hypothesis.strip(),
            "total_steps": steps,
            "remaining_steps": steps,
            "max_valley_drop": drop,
            "origin_anchor": dict(state["dev_anchor"]),
            "lease_trials": [],
            "started_at": _utc_now(),
        }
        state["lease"] = lease
        _write_json(self.state_path, state)
        return lease

    def abort_lease(self, reason: str = "manual abort") -> dict[str, Any]:
        cfg, state = self.require_initialized()
        lease = state.get("lease")
        if lease is None:
            return {"aborted": False, "reason": "no_active_lease"}
        genome_p = self.root / cfg["genome_rel"]
        shutil.copyfile(self.snaps_dir / "lease_origin.py", genome_p)
        state["dev_anchor"] = dict(lease["origin_anchor"])
        state["sigma_seed"] = float(lease["origin_anchor"].get("sigma_seed", state.get("sigma_seed", 0.0)))
        shutil.copyfile(self.snaps_dir / "lease_origin.py", self.snaps_dir / "dev_anchor.py")
        state["lease"] = None
        self._cleanup_lease_files()
        _write_json(self.state_path, state)
        return {"aborted": True, "reason": reason, "restored_anchor": state["dev_anchor"]["trial_id"]}

    def _next_trial_id(self, state: dict[str, Any]) -> str:
        n = int(state["next_trial_num"])
        state["next_trial_num"] = n + 1
        return f"trial-{n:04d}"

    @staticmethod
    def _paired_sigma(state: dict[str, Any]) -> float | None:
        """The current anchor's paired-difference sigma, if it has one.

        sigma_paired is anchor-bound state: it is measured by the Stage-2
        gate that *created* the current anchor (a KEPT or LEASE_MERGED
        candidate) and stored in the anchor record, so every rollback
        that restores an anchor (lease abort/prune, holdout rollback)
        restores its sigma with it. A discarded candidate never writes
        it: one heterogeneous outlier gate must not be able to blind the
        Stage-1 screen for every later step.
        """
        anchor = state.get("dev_anchor") or {}
        paired = anchor.get("sigma_paired", state.get("sigma_paired"))
        return None if paired is None else float(paired)

    @staticmethod
    def _noise_sigma(state: dict[str, Any]) -> float:
        """Sigma for Dev noise thresholds: paired differences, not levels.

        sigma_seed is stdev of loss levels across seeds and is dominated
        by seed difficulty eta(s) -- the component Paired CRN cancels.
        Once an anchor carries sigma_paired = stdev(d_j) from the gate
        that created it, that is the noise the Dev thresholds (Stage-1
        screen, single-seed win threshold) must scale with. Before the
        first kept gate (and in workspaces created before sigma_paired
        existed) we fall back to sigma_seed, preserving the old
        behaviour.

        This is a Dev statistic only. The Chamber B (Holdout) audit
        fallback deliberately does NOT use it: Dev paired dispersion is
        not measured Holdout paired uncertainty, and a discarded Dev
        candidate must not be able to widen the Holdout acceptance
        tolerance for a pending anchor.
        """
        paired = KenshoWorkspace._paired_sigma(state)
        if paired is not None:
            return paired
        return float(state.get("sigma_seed", 0.0))

    def _win_threshold(self, cfg: dict[str, Any], state: dict[str, Any]) -> float:
        return max(float(cfg["min_improvement"]), float(cfg["noise_k"]) * self._noise_sigma(state))

    def _handle_failure_rollback(
        self,
        *,
        genome_p: Path,
        state: dict[str, Any],
        lease: dict[str, Any] | None,
        trial_id: str,
    ) -> None:
        if lease is None:
            shutil.copyfile(self.snaps_dir / "dev_anchor.py", genome_p)
            state["discards_since_win"] = int(state.get("discards_since_win", 0)) + 1
            return

        lease["lease_trials"].append(trial_id)
        rem = int(lease["remaining_steps"]) - 1
        step_snap = self.snaps_dir / "lease_step.py"
        if rem > 0 and step_snap.is_file():
            # Preserve validated Lease Step-1 progress across a Step-2 syntax/invariant fault
            shutil.copyfile(step_snap, genome_p)
            lease["remaining_steps"] = rem
        else:
            shutil.copyfile(self.snaps_dir / "lease_origin.py", genome_p)
            shutil.copyfile(self.snaps_dir / "lease_origin.py", self.snaps_dir / "dev_anchor.py")
            state["dev_anchor"] = dict(lease["origin_anchor"])
            state["sigma_seed"] = float(lease["origin_anchor"].get("sigma_seed", state.get("sigma_seed", 0.0)))
            state["lease"] = None
            self._cleanup_lease_files()

    def _maybe_trigger_auto_audit(
        self,
        *,
        cfg: dict[str, Any],
        state: dict[str, Any],
        run_seed: int,
        rec: dict[str, Any],
    ) -> None:
        if state.get("lease") is not None:
            return
        k_audit = int(cfg.get("audit_every_k_wins", 3))
        if k_audit <= 0:
            return
        wins_pending = int(state.get("dev_wins_since_audit", 0))
        stall_limit = max(4, 2 * k_audit)
        if wins_pending >= k_audit or (
            wins_pending > 0 and int(state.get("discards_since_win", 0)) >= stall_limit
        ):
            rec["auto_holdout_audit"] = self.audit(seed=run_seed)

    def evaluate(self, *, hypothesis: str, seed: int | None = None) -> dict[str, Any]:
        cfg, state = self.require_initialized()
        if state.get("exam_opened"):
            raise ExamAlreadyOpenedError("Workspace is permanently frozen after opening Chamber C (Exam).")

        oracle_p = self.root / cfg["oracle_rel"]
        genome_p = self.root / cfg["genome_rel"]
        checks_p = self._checks_path(cfg)
        lease = state.get("lease")

        # Fail-closed BEFORE committing any un-auditable trial when Chamber B budget is exhausted
        if int(cfg.get("audit_every_k_wins", 3)) > 0:
            vault = self._load_or_migrate_vault(state, cfg)
            if int(vault.get("budget_remaining", 0)) <= 0:
                restore_src = self.snaps_dir / ("lease_origin.py" if lease is not None else "dev_anchor.py")
                if restore_src.is_file():
                    shutil.copyfile(restore_src, genome_p)
                raise HoldoutBudgetExhaustedError(
                    "Chamber B reusable holdout budget exhausted (0 queries remaining). "
                    "Freeze mutations and run one-shot `kensho exam`."
                )

        p_seeds = [int(s) for s in (cfg.get("paired_seeds") or [])]
        if seed is not None and len(p_seeds) >= 2 and int(seed) != p_seeds[0]:
            raise ValueError(
                f"Cannot override single --seed={seed} when Paired CRN paired_seeds={p_seeds} is active."
            )
        run_seed = int(seed) if seed is not None else (p_seeds[0] if p_seeds else int(cfg["default_seed"]))
        trial_id = self._next_trial_id(state)

        ref_anchor = lease["origin_anchor"] if lease is not None else state["dev_anchor"]
        parent_trial_id = str(ref_anchor["trial_id"])
        anchor_loss = float(ref_anchor["dev_loss"])
        anchor_ast = int(ref_anchor["ast_nodes"])
        g_hash = sha256_file(genome_p) if genome_p.is_file() else ""

        # Stage 1: Syntax/AST safety + primary screen seed + functional invariant gate
        try:
            comp = measure_complexity(genome_p)
            dev_res: ChamberResult = self._run_guarded_chamber(
                oracle_script=oracle_p,
                genome_script=genome_p,
                chamber="dev",
                seed=run_seed,
                time_budget_s=cfg["time_budget_s"],
                checks_script=checks_p,
            )
        except GenomeExecutionError as exc:
            self._handle_failure_rollback(genome_p=genome_p, state=state, lease=lease, trial_id=trial_id)
            _write_json(self.state_path, state)
            rec = {
                "trial_id": trial_id,
                "parent_trial_id": parent_trial_id,
                "timestamp_utc": _utc_now(),
                "verdict": "CRASHED",
                "reason": str(exc),
                "metric": state.get("metric", "val_bpb"),
                "dev_loss": None,
                "eff_loss": None,
                "mdl_penalty": 0.0,
                "anchor_loss": anchor_loss,
                "horizon_slope": None,
                "diverging_tail": False,
                "invariants_ok": False,
                "failed_invariants": [],
                "ast_nodes": 0,
                "code_lines": 0,
                "steps": 0,
                "elapsed_s": 0.0,
                "genome_sha256": g_hash,
                "hypothesis": hypothesis,
            }
            _append_jsonl(self.ledger_path, rec)
            _append_tsv(self.root, rec)
            self._maybe_trigger_auto_audit(cfg=cfg, state=state, run_seed=run_seed, rec=rec)
            return rec

        mdl_penalty = float(cfg["mdl_lambda"]) * max(0, comp.ast_nodes - anchor_ast)

        # Explicit separation: BROKEN_INVARIANT vs metric/noise DISCARDED vs CRASHED
        if not dev_res.invariants_ok:
            self._handle_failure_rollback(genome_p=genome_p, state=state, lease=lease, trial_id=trial_id)
            _write_json(self.state_path, state)
            rec = {
                "trial_id": trial_id,
                "parent_trial_id": parent_trial_id,
                "timestamp_utc": _utc_now(),
                "verdict": "BROKEN_INVARIANT",
                "reason": f"functional_invariant_violated ({', '.join(dev_res.failed_invariants)})",
                "metric": dev_res.metric_name,
                "dev_loss": round(dev_res.loss, 6),
                "eff_loss": round(dev_res.loss + mdl_penalty, 6),
                "mdl_penalty": round(mdl_penalty, 6),
                "anchor_loss": round(anchor_loss, 6),
                "horizon_slope": dev_res.horizon_slope,
                "diverging_tail": dev_res.diverging_tail,
                "invariants_ok": False,
                "failed_invariants": list(dev_res.failed_invariants),
                "ast_nodes": comp.ast_nodes,
                "code_lines": comp.code_lines,
                "steps": dev_res.steps,
                "elapsed_s": dev_res.elapsed_s,
                "genome_sha256": g_hash,
                "hypothesis": hypothesis,
            }
            _append_jsonl(self.ledger_path, rec)
            _append_tsv(self.root, rec)
            self._maybe_trigger_auto_audit(cfg=cfg, state=state, run_seed=run_seed, rec=rec)
            return rec

        verdict: str
        reason: str
        paired_gate_dict: dict[str, Any] | None = None
        finished_lease_trials: list[str] | None = None
        reported_dev_loss = dev_res.loss
        reported_eff_loss = dev_res.loss + mdl_penalty
        reported_anchor_loss = anchor_loss
        reported_slope = dev_res.horizon_slope
        reported_diverging = dev_res.diverging_tail
        reported_elapsed = dev_res.elapsed_s
        reported_steps = dev_res.steps

        if len(p_seeds) >= 2:
            seed_losses_map = ref_anchor.get("seed_losses") or {}
            anchor_s0_loss = float(seed_losses_map.get(str(run_seed), anchor_loss))
            stage1_eff_gain = anchor_s0_loss - (dev_res.loss + mdl_penalty)
            tail_blocked_s0 = bool(cfg["require_non_diverging_tail"]) and dev_res.diverging_tail
            # The screen is a throughput heuristic, not a statistical
            # decision (the paired gate is). A degenerate sigma_paired of
            # exactly 0.0 -- e.g. a deterministic cartridge after a uniform
            # kept step -- cannot distinguish "true zero paired noise"
            # from "heterogeneity not measured yet", and using it as the
            # screen sigma would absorb: every heterogeneous candidate
            # whose screen seed dips below -min_improvement would be
            # discarded before Stage 2 could ever re-measure sigma. So
            # for screening only, an exact-zero paired sigma falls back
            # to the level sigma; the win threshold keeps the paired one.
            screen_sigma = self._noise_sigma(state)
            if screen_sigma == 0.0:
                screen_sigma = float(state.get("sigma_seed", 0.0))
            screen_margin = max(
                float(cfg["min_improvement"]),
                1.5 * screen_sigma,
                1e-4,
            )

            need_stage2 = True
            if lease is None and tail_blocked_s0:
                need_stage2 = False
                verdict = "DISCARDED"
                reason = f"diverging_tail (horizon_slope={dev_res.horizon_slope} on seed {run_seed})"
                shutil.copyfile(self.snaps_dir / "dev_anchor.py", genome_p)
            elif lease is None and stage1_eff_gain < -screen_margin:
                need_stage2 = False
                verdict = "DISCARDED"
                reason = (
                    f"stage1_screen_regression (seed={run_seed}, eff_loss={dev_res.loss + mdl_penalty:.6f} "
                    f">= anchor_seed_loss={anchor_s0_loss:.6f} + margin={screen_margin:.6f})"
                )
                shutil.copyfile(self.snaps_dir / "dev_anchor.py", genome_p)
            elif lease is not None and (tail_blocked_s0 or stage1_eff_gain < 0.0):
                need_stage2 = False
                lease["lease_trials"].append(trial_id)
                drop = (dev_res.loss + mdl_penalty) - anchor_s0_loss
                rem = int(lease["remaining_steps"]) - 1
                if rem > 0 and drop <= float(lease["max_valley_drop"]):
                    verdict = "LEASE_STEP"
                    reason = (
                        f"in_valley_corridor (drop={drop:.6f} <= max={lease['max_valley_drop']:.6f}, "
                        f"remaining_steps={rem})"
                    )
                    lease["remaining_steps"] = rem
                    shutil.copyfile(genome_p, self.snaps_dir / "lease_step.py")
                else:
                    verdict = "LEASE_PRUNED"
                    finished_lease_trials = list(lease["lease_trials"])
                    why = (
                        "exceeded_valley_corridor"
                        if drop > float(lease["max_valley_drop"])
                        else "lease_steps_exhausted"
                    )
                    reason = (
                        f"{why} (drop={drop:.6f}, origin={anchor_s0_loss:.6f}); "
                        f"rolled back to {ref_anchor['trial_id']}"
                    )
                    shutil.copyfile(self.snaps_dir / "lease_origin.py", genome_p)
                    shutil.copyfile(self.snaps_dir / "lease_origin.py", self.snaps_dir / "dev_anchor.py")
                    state["dev_anchor"] = dict(lease["origin_anchor"])
                    state["sigma_seed"] = float(lease["origin_anchor"].get("sigma_seed", state.get("sigma_seed", 0.0)))
                    state["lease"] = None
                    self._cleanup_lease_files()

            if need_stage2:
                ref_genome_p = self.snaps_dir / ("lease_origin.py" if lease is not None else "dev_anchor.py")
                anc_losses: list[float] = []
                cand_losses: list[float] = []
                cand_results: list[ChamberResult] = []
                total_stage2_elapsed = 0.0

                try:
                    for idx, s in enumerate(p_seeds):
                        if idx == 0 and s == run_seed:
                            c_res = dev_res
                            a_res = self._run_guarded_chamber(
                                oracle_script=oracle_p,
                                genome_script=ref_genome_p,
                                chamber="dev",
                                seed=s,
                                time_budget_s=cfg["time_budget_s"],
                                checks_script=checks_p,
                            )
                            total_stage2_elapsed += c_res.elapsed_s + a_res.elapsed_s
                        elif idx % 2 == 1:
                            a_res = self._run_guarded_chamber(
                                oracle_script=oracle_p,
                                genome_script=ref_genome_p,
                                chamber="dev",
                                seed=s,
                                time_budget_s=cfg["time_budget_s"],
                                checks_script=checks_p,
                            )
                            c_res = self._run_guarded_chamber(
                                oracle_script=oracle_p,
                                genome_script=genome_p,
                                chamber="dev",
                                seed=s,
                                time_budget_s=cfg["time_budget_s"],
                                checks_script=checks_p,
                            )
                            total_stage2_elapsed += a_res.elapsed_s + c_res.elapsed_s
                        else:
                            c_res = self._run_guarded_chamber(
                                oracle_script=oracle_p,
                                genome_script=genome_p,
                                chamber="dev",
                                seed=s,
                                time_budget_s=cfg["time_budget_s"],
                                checks_script=checks_p,
                            )
                            a_res = self._run_guarded_chamber(
                                oracle_script=oracle_p,
                                genome_script=ref_genome_p,
                                chamber="dev",
                                seed=s,
                                time_budget_s=cfg["time_budget_s"],
                                checks_script=checks_p,
                            )
                            total_stage2_elapsed += c_res.elapsed_s + a_res.elapsed_s

                        if not c_res.invariants_ok:
                            self._handle_failure_rollback(
                                genome_p=genome_p, state=state, lease=lease, trial_id=trial_id
                            )
                            _write_json(self.state_path, state)
                            rec = {
                                "trial_id": trial_id,
                                "parent_trial_id": parent_trial_id,
                                "timestamp_utc": _utc_now(),
                                "verdict": "BROKEN_INVARIANT",
                                "reason": (
                                    f"functional_invariant_violated_on_seed_{s} "
                                    f"({', '.join(c_res.failed_invariants)})"
                                ),
                                "metric": c_res.metric_name,
                                "dev_loss": round(c_res.loss, 6),
                                "eff_loss": round(c_res.loss + mdl_penalty, 6),
                                "mdl_penalty": round(mdl_penalty, 6),
                                "anchor_loss": round(a_res.loss, 6),
                                "horizon_slope": c_res.horizon_slope,
                                "diverging_tail": c_res.diverging_tail,
                                "invariants_ok": False,
                                "failed_invariants": list(c_res.failed_invariants),
                                "ast_nodes": comp.ast_nodes,
                                "code_lines": comp.code_lines,
                                "steps": c_res.steps,
                                "elapsed_s": round(total_stage2_elapsed, 4),
                                "genome_sha256": g_hash,
                                "hypothesis": hypothesis,
                            }
                            _append_jsonl(self.ledger_path, rec)
                            _append_tsv(self.root, rec)
                            self._maybe_trigger_auto_audit(cfg=cfg, state=state, run_seed=run_seed, rec=rec)
                            return rec

                        anc_losses.append(a_res.loss)
                        cand_losses.append(c_res.loss)
                        cand_results.append(c_res)
                except GenomeExecutionError as exc:
                    self._handle_failure_rollback(genome_p=genome_p, state=state, lease=lease, trial_id=trial_id)
                    _write_json(self.state_path, state)
                    rec = {
                        "trial_id": trial_id,
                        "parent_trial_id": parent_trial_id,
                        "timestamp_utc": _utc_now(),
                        "verdict": "CRASHED",
                        "reason": f"stage2_paired_crash: {exc}",
                        "metric": state.get("metric", "val_bpb"),
                        "dev_loss": None,
                        "eff_loss": None,
                        "mdl_penalty": round(mdl_penalty, 6),
                        "anchor_loss": anchor_loss,
                        "horizon_slope": None,
                        "diverging_tail": False,
                        "invariants_ok": False,
                        "failed_invariants": [],
                        "ast_nodes": comp.ast_nodes,
                        "code_lines": comp.code_lines,
                        "steps": 0,
                        "elapsed_s": round(total_stage2_elapsed, 4),
                        "genome_sha256": g_hash,
                        "hypothesis": hypothesis,
                    }
                    _append_jsonl(self.ledger_path, rec)
                    _append_tsv(self.root, rec)
                    self._maybe_trigger_auto_audit(cfg=cfg, state=state, run_seed=run_seed, rec=rec)
                    return rec

                gate = evaluate_paired_crn_gate(
                    seeds=p_seeds,
                    anchor_losses=anc_losses,
                    candidate_losses=cand_losses,
                    mdl_penalty=mdl_penalty,
                    min_improvement=float(cfg["min_improvement"]),
                    alpha=float(cfg.get("paired_alpha", 0.05)),
                )
                paired_gate_dict = asdict(gate)
                mean_cand = statistics.mean(cand_losses)
                mean_anc = statistics.mean(anc_losses)
                slopes = [r.horizon_slope for r in cand_results if r.horizon_slope is not None]
                reported_dev_loss = mean_cand
                reported_eff_loss = mean_cand + mdl_penalty
                reported_anchor_loss = mean_anc
                reported_slope = round(statistics.mean(slopes), 6) if slopes else None
                reported_diverging = any(r.diverging_tail for r in cand_results)
                reported_elapsed = round(total_stage2_elapsed, 4)
                reported_steps = int(statistics.mean(r.steps for r in cand_results))
                any_tail_blocked = bool(cfg["require_non_diverging_tail"]) and reported_diverging
                cand_seed_map = {str(s): round(l, 6) for s, l in zip(p_seeds, cand_losses)}
                new_sigma = round(statistics.stdev(cand_losses), 6)
                # This gate's paired-difference dispersion. It becomes the
                # workspace sigma_paired ONLY if this candidate becomes the
                # new anchor (KEPT / LEASE_MERGED below): sigma_paired is
                # anchor-bound, so a discarded candidate -- in particular
                # one heterogeneous outlier -- cannot move the thresholds
                # every later step is judged by. (The constant mdl_penalty
                # shifts d_j without changing its stdev.)
                gate_paired_sigma = round(
                    statistics.stdev(
                        [a - c for a, c in zip(anc_losses, cand_losses)]
                    ),
                    6,
                )

                if lease is None:
                    if any_tail_blocked:
                        verdict = "DISCARDED"
                        reason = f"diverging_tail (mean_horizon_slope={reported_slope})"
                        shutil.copyfile(self.snaps_dir / "dev_anchor.py", genome_p)
                    elif gate.passed:
                        verdict = "KEPT"
                        reason = f"{gate.reason} (mdl_penalty={mdl_penalty:.6f})"
                        shutil.copyfile(genome_p, self.snaps_dir / "dev_anchor.py")
                        shutil.copyfile(genome_p, self.trial_snaps_dir / f"{trial_id}.py")
                        state["sigma_seed"] = new_sigma
                        state["sigma_paired"] = gate_paired_sigma
                        state["calibrated"] = True
                        state["dev_anchor"] = {
                            "trial_id": trial_id,
                            "dev_loss": round(mean_cand, 6),
                            "seed_losses": cand_seed_map,
                            "sigma_seed": new_sigma,
                            "sigma_paired": gate_paired_sigma,
                            "ast_nodes": comp.ast_nodes,
                            "code_lines": comp.code_lines,
                            "genome_sha256": g_hash,
                            "horizon_slope": reported_slope,
                        }
                        state["dev_wins_since_audit"] = int(state.get("dev_wins_since_audit", 0)) + 1
                        state.setdefault("pending_dev_win_trials", []).append(trial_id)
                    else:
                        verdict = "DISCARDED"
                        reason = gate.reason
                        shutil.copyfile(self.snaps_dir / "dev_anchor.py", genome_p)
                else:
                    lease["lease_trials"].append(trial_id)
                    if not any_tail_blocked and gate.passed:
                        verdict = "LEASE_MERGED"
                        finished_lease_trials = list(lease["lease_trials"])
                        reason = f"valley_crossed! {gate.reason} vs origin {ref_anchor['trial_id']}"
                        shutil.copyfile(genome_p, self.snaps_dir / "dev_anchor.py")
                        shutil.copyfile(genome_p, self.trial_snaps_dir / f"{trial_id}.py")
                        state["sigma_seed"] = new_sigma
                        state["sigma_paired"] = gate_paired_sigma
                        state["calibrated"] = True
                        state["dev_anchor"] = {
                            "trial_id": trial_id,
                            "dev_loss": round(mean_cand, 6),
                            "seed_losses": cand_seed_map,
                            "sigma_seed": new_sigma,
                            "sigma_paired": gate_paired_sigma,
                            "ast_nodes": comp.ast_nodes,
                            "code_lines": comp.code_lines,
                            "genome_sha256": g_hash,
                            "horizon_slope": reported_slope,
                        }
                        state["lease"] = None
                        self._cleanup_lease_files()
                        state["dev_wins_since_audit"] = int(state.get("dev_wins_since_audit", 0)) + 1
                        state.setdefault("pending_dev_win_trials", []).append(trial_id)
                    else:
                        drop = reported_eff_loss - mean_anc
                        rem = int(lease["remaining_steps"]) - 1
                        if rem > 0 and drop <= float(lease["max_valley_drop"]):
                            verdict = "LEASE_STEP"
                            reason = (
                                f"in_valley_corridor ({gate.reason}; drop={drop:.6f} <= "
                                f"max={lease['max_valley_drop']:.6f}, remaining_steps={rem})"
                            )
                            lease["remaining_steps"] = rem
                            shutil.copyfile(genome_p, self.snaps_dir / "lease_step.py")
                        else:
                            verdict = "LEASE_PRUNED"
                            finished_lease_trials = list(lease["lease_trials"])
                            why = (
                                "exceeded_valley_corridor"
                                if drop > float(lease["max_valley_drop"])
                                else "lease_steps_exhausted"
                            )
                            reason = (
                                f"{why} ({gate.reason}; drop={drop:.6f}); "
                                f"rolled back to {ref_anchor['trial_id']}"
                            )
                            shutil.copyfile(self.snaps_dir / "lease_origin.py", genome_p)
                            shutil.copyfile(self.snaps_dir / "lease_origin.py", self.snaps_dir / "dev_anchor.py")
                            state["dev_anchor"] = dict(lease["origin_anchor"])
                            state["sigma_seed"] = float(
                                lease["origin_anchor"].get("sigma_seed", state.get("sigma_seed", 0.0))
                            )
                            state["lease"] = None
                            self._cleanup_lease_files()
        else:
            # Single-seed v0.1.0-compatible evaluation mode
            eff_loss = dev_res.loss + mdl_penalty
            gain = anchor_loss - eff_loss
            threshold = self._win_threshold(cfg, state)
            tail_blocked = bool(cfg["require_non_diverging_tail"]) and dev_res.diverging_tail
            reported_eff_loss = eff_loss

            if lease is None:
                if tail_blocked:
                    verdict = "DISCARDED"
                    reason = f"diverging_tail (horizon_slope={dev_res.horizon_slope})"
                    shutil.copyfile(self.snaps_dir / "dev_anchor.py", genome_p)
                elif gain >= threshold:
                    verdict = "KEPT"
                    reason = f"gain={gain:.6f} >= threshold={threshold:.6f} (mdl_penalty={mdl_penalty:.6f})"
                    shutil.copyfile(genome_p, self.snaps_dir / "dev_anchor.py")
                    shutil.copyfile(genome_p, self.trial_snaps_dir / f"{trial_id}.py")
                    state["dev_anchor"] = {
                        "trial_id": trial_id,
                        "dev_loss": round(dev_res.loss, 6),
                        "seed_losses": {str(run_seed): round(dev_res.loss, 6)},
                        "sigma_seed": float(state.get("sigma_seed", 0.0)),
                        "ast_nodes": comp.ast_nodes,
                        "code_lines": comp.code_lines,
                        "genome_sha256": g_hash,
                        "horizon_slope": dev_res.horizon_slope,
                    }
                    state["dev_wins_since_audit"] = int(state.get("dev_wins_since_audit", 0)) + 1
                    state.setdefault("pending_dev_win_trials", []).append(trial_id)
                else:
                    verdict = "DISCARDED"
                    if dev_res.loss < anchor_loss:
                        reason = (
                            f"within_noise_or_mdl_bloat (raw_gain={anchor_loss - dev_res.loss:.6f}, "
                            f"mdl_penalty={mdl_penalty:.6f}, eff_gain={gain:.6f} < threshold={threshold:.6f})"
                        )
                    else:
                        reason = f"regression (eff_loss={eff_loss:.6f} >= anchor={anchor_loss:.6f})"
                    shutil.copyfile(self.snaps_dir / "dev_anchor.py", genome_p)
            else:
                lease["lease_trials"].append(trial_id)
                if not tail_blocked and gain >= threshold:
                    verdict = "LEASE_MERGED"
                    finished_lease_trials = list(lease["lease_trials"])
                    reason = (
                        f"valley_crossed! beat origin {ref_anchor['trial_id']} by {gain:.6f} >= {threshold:.6f}"
                    )
                    shutil.copyfile(genome_p, self.snaps_dir / "dev_anchor.py")
                    shutil.copyfile(genome_p, self.trial_snaps_dir / f"{trial_id}.py")
                    state["dev_anchor"] = {
                        "trial_id": trial_id,
                        "dev_loss": round(dev_res.loss, 6),
                        "seed_losses": {str(run_seed): round(dev_res.loss, 6)},
                        "sigma_seed": float(state.get("sigma_seed", 0.0)),
                        "ast_nodes": comp.ast_nodes,
                        "code_lines": comp.code_lines,
                        "genome_sha256": g_hash,
                        "horizon_slope": dev_res.horizon_slope,
                    }
                    state["lease"] = None
                    self._cleanup_lease_files()
                    state["dev_wins_since_audit"] = int(state.get("dev_wins_since_audit", 0)) + 1
                    state.setdefault("pending_dev_win_trials", []).append(trial_id)
                else:
                    drop = eff_loss - anchor_loss
                    rem = int(lease["remaining_steps"]) - 1
                    if rem > 0 and drop <= float(lease["max_valley_drop"]):
                        verdict = "LEASE_STEP"
                        reason = (
                            f"in_valley_corridor (drop={drop:.6f} <= max={lease['max_valley_drop']:.6f}, "
                            f"remaining_steps={rem})"
                        )
                        lease["remaining_steps"] = rem
                        shutil.copyfile(genome_p, self.snaps_dir / "lease_step.py")
                    else:
                        verdict = "LEASE_PRUNED"
                        finished_lease_trials = list(lease["lease_trials"])
                        why = (
                            "exceeded_valley_corridor"
                            if drop > float(lease["max_valley_drop"])
                            else "lease_steps_exhausted"
                        )
                        reason = (
                            f"{why} (drop={drop:.6f}, origin={anchor_loss:.6f}); "
                            f"rolled back to {ref_anchor['trial_id']}"
                        )
                        shutil.copyfile(self.snaps_dir / "lease_origin.py", genome_p)
                        shutil.copyfile(self.snaps_dir / "lease_origin.py", self.snaps_dir / "dev_anchor.py")
                        state["dev_anchor"] = dict(lease["origin_anchor"])
                        state["sigma_seed"] = float(
                            lease["origin_anchor"].get("sigma_seed", state.get("sigma_seed", 0.0))
                        )
                        state["lease"] = None
                        self._cleanup_lease_files()

        if verdict in ("KEPT", "LEASE_MERGED"):
            state["discards_since_win"] = 0
        elif state.get("lease") is None and verdict in ("DISCARDED", "LEASE_PRUNED"):
            state["discards_since_win"] = int(state.get("discards_since_win", 0)) + 1

        _write_json(self.state_path, state)
        rec = {
            "trial_id": trial_id,
            "parent_trial_id": parent_trial_id,
            "timestamp_utc": _utc_now(),
            "verdict": verdict,
            "reason": reason,
            "metric": dev_res.metric_name,
            "dev_loss": round(reported_dev_loss, 6),
            "eff_loss": round(reported_eff_loss, 6),
            "mdl_penalty": round(mdl_penalty, 6),
            "anchor_loss": round(reported_anchor_loss, 6),
            "horizon_slope": reported_slope,
            "diverging_tail": reported_diverging,
            "invariants_ok": True,
            "failed_invariants": [],
            "ast_nodes": comp.ast_nodes,
            "code_lines": comp.code_lines,
            "steps": reported_steps,
            "elapsed_s": reported_elapsed,
            "genome_sha256": g_hash,
            "hypothesis": hypothesis,
        }
        if paired_gate_dict is not None:
            rec["paired_gate"] = paired_gate_dict
        if finished_lease_trials is not None:
            rec["lease_trials"] = finished_lease_trials

        _append_jsonl(self.ledger_path, rec)
        _append_tsv(self.root, rec)

        if cfg.get("git_commits") and verdict in ("KEPT", "LEASE_MERGED"):
            _maybe_git_commit(
                self.root,
                [cfg["genome_rel"], "results.tsv", "laws.md"],
                f"kensho({trial_id}): {verdict} {dev_res.metric_name}={reported_dev_loss:.6f} — {hypothesis}",
            )

        self._maybe_trigger_auto_audit(cfg=cfg, state=state, run_seed=run_seed, rec=rec)
        return rec

    def audit(self, *, seed: int | None = None) -> dict[str, Any]:
        """Run Chamber B (Reusable Holdout / Thresholdout) and either promote or rollback."""
        cfg, state = self.require_initialized()
        if state.get("exam_opened"):
            raise ExamAlreadyOpenedError("Workspace is frozen after Chamber C (Exam).")
        if state.get("lease") is not None:
            raise RuntimeError("Cannot run holdout audit while a valley-crossing lease is mid-flight.")
        if int(state.get("dev_wins_since_audit", 0)) == 0:
            return {
                "audited": False,
                "reason": "no_unverified_dev_wins",
                "verified_anchor": state["verified_anchor"]["trial_id"],
            }

        vault = self._load_or_migrate_vault(state, cfg)
        if int(vault.get("budget_remaining", 0)) <= 0:
            raise HoldoutBudgetExhaustedError(
                "Chamber B reusable holdout budget exhausted (0 queries remaining). "
                "Freeze mutations and run one-shot `kensho exam`."
            )

        oracle_p = self.root / cfg["oracle_rel"]
        genome_p = self.root / cfg["genome_rel"]
        checks_p = self._checks_path(cfg)
        p_seeds = [int(s) for s in (cfg.get("paired_seeds") or [])]
        run_seed = int(seed if seed is not None else cfg["default_seed"])
        eval_seeds = tuple(p_seeds) if len(p_seeds) >= 2 else (run_seed,)
        trial_id = self._next_trial_id(state)

        prev_verified = state["verified_anchor"]
        cur_dev = state["dev_anchor"]
        pending_trials = list(state.get("pending_dev_win_trials", []))
        state["holdout_audits_count"] = int(state.get("holdout_audits_count", 0)) + 1
        q_idx = int(vault.get("query_index", 0)) + 1
        vault["query_index"] = q_idx

        hold_results: list[ChamberResult] = []
        failed_invs: list[str] = []
        hold_crashed_msg: str | None = None

        try:
            for s in eval_seeds:
                hr = self._run_guarded_chamber(
                    oracle_script=oracle_p,
                    genome_script=genome_p,
                    chamber="holdout",
                    seed=s,
                    time_budget_s=cfg["time_budget_s"],
                    checks_script=checks_p,
                )
                hold_results.append(hr)
                if not hr.invariants_ok:
                    for item in hr.failed_invariants:
                        if item not in failed_invs:
                            failed_invs.append(item)
        except GenomeExecutionError as exc:
            hold_crashed_msg = str(exc)[:180]

        total_elapsed = round(sum(r.elapsed_s for r in hold_results), 4)
        slopes = [r.horizon_slope for r in hold_results if r.horizon_slope is not None]
        mean_slope = round(statistics.mean(slopes), 6) if slopes else None
        metric_name = hold_results[0].metric_name if hold_results else str(state.get("metric", "val_bpb"))

        if hold_crashed_msg is not None:
            generalizes = False
            budget_cost = 4
            audit_reason = "holdout_execution_crashed"
            hold_loss = float("inf")
            cur_hold_seed_map: dict[str, float] = {}
        elif failed_invs:
            generalizes = False
            budget_cost = 4
            audit_reason = f"holdout_functional_invariant_violated ({', '.join(failed_invs)})"
            hold_loss = statistics.mean(r.loss for r in hold_results)
            cur_hold_seed_map = {}
        else:
            cur_hold_losses = [r.loss for r in hold_results]
            cur_hold_seed_map = {str(s): round(hl, 6) for s, hl in zip(eval_seeds, cur_hold_losses)}
            hold_loss = statistics.mean(cur_hold_losses)

            prev_hold_loss = float(vault["verified_holdout_loss"])
            best_hold_loss = float(vault.get("best_verified_holdout_loss", prev_hold_loss))
            prev_hold_seed_map = vault.get("verified_holdout_seed_losses") or {}
            if len(eval_seeds) >= 2 and all(str(s) in prev_hold_seed_map for s in eval_seeds):
                paired_h_diffs = [
                    float(prev_hold_seed_map[str(s)]) - hl
                    for s, hl in zip(eval_seeds, cur_hold_losses)
                ]
                se_hold = statistics.stdev(paired_h_diffs) / (len(eval_seeds) ** 0.5)
                t_crit = student_t_quantile(1.0 - float(cfg.get("paired_alpha", 0.05)), len(eval_seeds) - 1)
                tol = max(float(cfg["holdout_tolerance"]), t_crit * se_hold)
            else:
                # Legacy fallback (no paired Holdout seed map): keep the
                # pre-sigma_paired behaviour exactly. This tolerance guards
                # Holdout acceptance, so it scales with the level statistic
                # sigma_seed, never with sigma_paired -- that is an
                # anchor-bound Dev dispersion, not measured Holdout
                # uncertainty, and substituting it would change (widen or
                # over-tighten) the promised legacy tolerance; in
                # particular a discarded Dev candidate must not be able
                # to change this fallback for an unchanged pending anchor.
                sigma_eff = float(state.get("sigma_seed", 0.0)) / (len(eval_seeds) ** 0.5)
                tol = max(float(cfg["holdout_tolerance"]), float(cfg["noise_k"]) * sigma_eff)

            decision = evaluate_reusable_holdout(
                dev_anchor_loss=float(cur_dev["dev_loss"]),
                prev_verified_dev_loss=float(prev_verified["dev_loss"]),
                holdout_loss=hold_loss,
                prev_verified_holdout_loss=prev_hold_loss,
                best_verified_holdout_loss=best_hold_loss,
                tolerance=tol,
                thresholdout_sigma=float(cfg.get("thresholdout_sigma", 0.001)),
                secret_hex=str(vault["secret_hex"]),
                query_index=q_idx,
            )
            generalizes = decision.generalizes
            budget_cost = decision.budget_cost
            audit_reason = decision.reason

        vault["budget_remaining"] = max(0, int(vault["budget_remaining"]) - budget_cost)

        if generalizes:
            verdict = "VERIFIED_ANCHOR"
            best_hold_prev = float(vault.get("best_verified_holdout_loss", hold_loss))
            vault["verified_holdout_loss"] = round(hold_loss, 6)
            vault["verified_holdout_seed_losses"] = cur_hold_seed_map
            vault["best_verified_holdout_loss"] = round(min(best_hold_prev, hold_loss), 6)
            _write_json(self.vault_path, vault, private=True)

            shutil.copyfile(genome_p, self.snaps_dir / "verified_anchor.py")
            shutil.copyfile(genome_p, self.trial_snaps_dir / f"{trial_id}.py")
            state["verified_anchor"] = {
                "trial_id": trial_id,
                "source_dev_trial": cur_dev["trial_id"],
                "dev_loss": cur_dev["dev_loss"],
                "seed_losses": dict(cur_dev.get("seed_losses") or {}),
                "sigma_seed": float(cur_dev.get("sigma_seed", state.get("sigma_seed", 0.0))),
                "sigma_paired": cur_dev.get("sigma_paired"),
                "ast_nodes": cur_dev["ast_nodes"],
                "code_lines": cur_dev["code_lines"],
                "genome_sha256": cur_dev["genome_sha256"],
            }
            state["dev_wins_since_audit"] = 0
            state["discards_since_win"] = 0
            state["pending_dev_win_trials"] = []
            _write_json(self.state_path, state)

            rec = {
                "trial_id": trial_id,
                "parent_trial_id": prev_verified["trial_id"],
                "source_dev_trial": cur_dev["trial_id"],
                "timestamp_utc": _utc_now(),
                "verdict": verdict,
                "reason": audit_reason,
                "promoted_trials": pending_trials,
                "metric": metric_name,
                "dev_loss": cur_dev["dev_loss"],
                "eff_loss": cur_dev["dev_loss"],
                "anchor_loss": prev_verified["dev_loss"],
                "horizon_slope": mean_slope,
                "invariants_ok": True,
                "failed_invariants": [],
                "ast_nodes": cur_dev["ast_nodes"],
                "code_lines": cur_dev["code_lines"],
                "elapsed_s": total_elapsed,
                "genome_sha256": cur_dev["genome_sha256"],
                "holdout_budget_remaining": vault["budget_remaining"],
                "hypothesis": f"Chamber B Reusable Holdout audit of {', '.join(pending_trials)}",
            }
            _append_jsonl(self.ledger_path, rec)
            _append_tsv(self.root, rec)
            return {
                "audited": True,
                "verdict": verdict,
                "trial_id": trial_id,
                "promoted_trials": pending_trials,
                "holdout_budget_remaining": vault["budget_remaining"],
            }

        # Validation overfitting, holdout crash, or holdout invariant violation -> rollback to VERIFIED_ANCHOR
        _write_json(self.vault_path, vault, private=True)
        verdict = "HOLDOUT_ROLLBACK"
        for inv_tid in pending_trials:
            inv_snap = self.trial_snaps_dir / f"{inv_tid}.py"
            if inv_snap.exists():
                inv_snap.unlink()
        shutil.copyfile(self.snaps_dir / "verified_anchor.py", genome_p)
        shutil.copyfile(self.snaps_dir / "verified_anchor.py", self.snaps_dir / "dev_anchor.py")
        restored_sigma = float(prev_verified.get("sigma_seed", state.get("sigma_seed", 0.0)))
        state["sigma_seed"] = restored_sigma
        state["sigma_paired"] = prev_verified.get("sigma_paired")
        state["dev_anchor"] = {
            "trial_id": prev_verified["trial_id"],
            "dev_loss": prev_verified["dev_loss"],
            "seed_losses": dict(prev_verified.get("seed_losses") or {}),
            "sigma_seed": restored_sigma,
            "sigma_paired": prev_verified.get("sigma_paired"),
            "ast_nodes": prev_verified["ast_nodes"],
            "code_lines": prev_verified["code_lines"],
            "genome_sha256": prev_verified["genome_sha256"],
            "horizon_slope": None,
        }
        state["dev_wins_since_audit"] = 0
        state["discards_since_win"] = 0
        state["pending_dev_win_trials"] = []
        _write_json(self.state_path, state)

        rec = {
            "trial_id": trial_id,
            "parent_trial_id": prev_verified["trial_id"],
            "timestamp_utc": _utc_now(),
            "verdict": verdict,
            "reason": f"validation_overfitting_detected ({audit_reason}); rolled back to {prev_verified['trial_id']}",
            "invalidated_trials": pending_trials,
            "metric": metric_name,
            "dev_loss": prev_verified["dev_loss"],
            "eff_loss": prev_verified["dev_loss"],
            "anchor_loss": prev_verified["dev_loss"],
            "horizon_slope": mean_slope,
            "invariants_ok": (hold_crashed_msg is None) and (len(failed_invs) == 0),
            "failed_invariants": failed_invs,
            "ast_nodes": prev_verified["ast_nodes"],
            "code_lines": prev_verified["code_lines"],
            "elapsed_s": total_elapsed,
            "genome_sha256": prev_verified["genome_sha256"],
            "holdout_budget_remaining": vault["budget_remaining"],
            "hypothesis": f"Holdout rollback invalidating {', '.join(pending_trials)}",
        }
        _append_jsonl(self.ledger_path, rec)
        _append_tsv(self.root, rec)
        if cfg.get("git_commits"):
            _maybe_git_commit(
                self.root,
                [cfg["genome_rel"], "results.tsv"],
                f"kensho({trial_id}): HOLDOUT_ROLLBACK to {prev_verified['trial_id']}",
            )
        return {
            "audited": True,
            "verdict": verdict,
            "trial_id": trial_id,
            "invalidated_trials": pending_trials,
            "restored_anchor": prev_verified["trial_id"],
            "holdout_budget_remaining": vault["budget_remaining"],
        }

    def exam(
        self,
        *,
        seeds: Sequence[int] | None = None,
        allow_unverified: bool = False,
    ) -> dict[str, Any]:
        """Open Chamber C (Blind One-Shot Exam) and permanently freeze the workspace."""
        cfg, state = self.require_initialized()
        if state.get("exam_opened"):
            raise ExamAlreadyOpenedError(
                "Chamber C (Exam) is strictly one-shot and has already been opened for this workspace."
            )
        if state.get("lease") is not None:
            raise RuntimeError("Cannot open Chamber C (Exam) while a valley-crossing lease is active.")

        pending_unverified = int(state.get("dev_wins_since_audit", 0))
        if pending_unverified > 0 and not allow_unverified:
            raise RuntimeError(
                f"Workspace has {pending_unverified} unverified Dev win(s) pending Chamber B audit. "
                f"Run `kensho audit` first, or pass `allow_unverified=True` (`--allow-unverified`) to "
                f"evaluate the last verified anchor ({state['verified_anchor']['trial_id']})."
            )

        oracle_p = self.root / cfg["oracle_rel"]
        checks_p = self._checks_path(cfg)
        baseline_p = self.snaps_dir / "baseline_anchor.py"
        if not baseline_p.is_file():
            baseline_p = self.trial_snaps_dir / "trial-0000.py"
        verified_p = self.snaps_dir / "verified_anchor.py"

        p_seeds = [int(s) for s in (cfg.get("paired_seeds") or [])]
        if seeds is not None:
            exam_seeds = tuple(int(s) for s in seeds)
        elif len(p_seeds) >= 2:
            exam_seeds = tuple(p_seeds)
        else:
            s0 = int(cfg["default_seed"])
            exam_seeds = (s0, s0 + 18, s0 + 36)
        if len(exam_seeds) < 2:
            raise ValueError("Chamber C (Exam) requires at least 2 paired seeds")

        base_comp = measure_complexity(baseline_p)
        ver_comp = measure_complexity(verified_p)
        mdl_penalty = float(cfg["mdl_lambda"]) * max(0, ver_comp.ast_nodes - base_comp.ast_nodes)

        base_losses: list[float] = []
        ver_losses: list[float] = []
        failed_invs: list[str] = []
        total_elapsed = 0.0

        # Lock workspace BEFORE running Chamber C so Exam can never be queried twice
        state["exam_opened"] = True
        trial_id = self._next_trial_id(state)
        _write_json(self.state_path, state)

        try:
            for idx, s in enumerate(exam_seeds):
                if idx % 2 == 0:
                    b_res = self._run_guarded_chamber(
                        oracle_script=oracle_p,
                        genome_script=baseline_p,
                        chamber="exam",
                        seed=s,
                        time_budget_s=cfg["time_budget_s"],
                        checks_script=checks_p,
                    )
                    v_res = self._run_guarded_chamber(
                        oracle_script=oracle_p,
                        genome_script=verified_p,
                        chamber="exam",
                        seed=s,
                        time_budget_s=cfg["time_budget_s"],
                        checks_script=checks_p,
                    )
                else:
                    v_res = self._run_guarded_chamber(
                        oracle_script=oracle_p,
                        genome_script=verified_p,
                        chamber="exam",
                        seed=s,
                        time_budget_s=cfg["time_budget_s"],
                        checks_script=checks_p,
                    )
                    b_res = self._run_guarded_chamber(
                        oracle_script=oracle_p,
                        genome_script=baseline_p,
                        chamber="exam",
                        seed=s,
                        time_budget_s=cfg["time_budget_s"],
                        checks_script=checks_p,
                    )
                total_elapsed += b_res.elapsed_s + v_res.elapsed_s
                base_losses.append(b_res.loss)
                ver_losses.append(v_res.loss)
                if not v_res.invariants_ok:
                    for item in v_res.failed_invariants:
                        if item not in failed_invs:
                            failed_invs.append(item)
        except GenomeExecutionError as exc:
            # Always persist a terminal crash receipt so a frozen workspace is never left without a record
            crash_receipt = {
                "schema": "kensho-exam-receipt/v2",
                "opened_at": _utc_now(),
                "trial_id": trial_id,
                "status": "CRASHED_ON_EXAM",
                "error": str(exc),
                "verified_anchor_trial": state["verified_anchor"]["trial_id"],
                "verified_genome_sha256": state["verified_anchor"]["genome_sha256"],
                "seeds": list(exam_seeds),
                "workspace_frozen": True,
            }
            _write_json(self.exam_receipt_path, crash_receipt)
            _append_jsonl(
                self.ledger_path,
                {
                    "trial_id": trial_id,
                    "parent_trial_id": state["verified_anchor"]["trial_id"],
                    "timestamp_utc": crash_receipt["opened_at"],
                    "verdict": "CHAMBER_C_EXAM",
                    "reason": f"exam_execution_crashed: {exc}",
                    "metric": state.get("metric", "val_bpb"),
                    "dev_loss": None,
                    "eff_loss": None,
                    "anchor_loss": None,
                    "horizon_slope": None,
                    "invariants_ok": False,
                    "failed_invariants": [],
                    "ast_nodes": ver_comp.ast_nodes,
                    "code_lines": ver_comp.code_lines,
                    "elapsed_s": round(total_elapsed, 4),
                    "genome_sha256": state["verified_anchor"]["genome_sha256"],
                    "hypothesis": f"One-shot Chamber C Exam (CRASHED) on {state['verified_anchor']['trial_id']}",
                },
            )
            raise

        mean_base = statistics.mean(base_losses)
        mean_ver = statistics.mean(ver_losses)
        gate = evaluate_paired_crn_gate(
            seeds=exam_seeds,
            anchor_losses=base_losses,
            candidate_losses=ver_losses,
            mdl_penalty=mdl_penalty,
            min_improvement=float(cfg["min_improvement"]),
            alpha=float(cfg.get("paired_alpha", 0.05)),
        )
        paired_summary = asdict(gate)

        receipt = {
            "schema": "kensho-exam-receipt/v2",
            "opened_at": _utc_now(),
            "trial_id": trial_id,
            "status": "COMPLETED",
            "verified_anchor_trial": state["verified_anchor"]["trial_id"],
            "verified_genome_sha256": state["verified_anchor"]["genome_sha256"],
            "unverified_dev_wins_ignored": pending_unverified,
            "seeds": list(exam_seeds),
            "metric": state.get("metric", "val_bpb"),
            "baseline_exam_loss": round(mean_base, 6),
            "verified_exam_loss": round(mean_ver, 6),
            "raw_exam_gain": round(mean_base - mean_ver, 6),
            "mdl_penalty_vs_baseline": round(mdl_penalty, 6),
            "invariants_ok": len(failed_invs) == 0,
            "failed_invariants": failed_invs,
            "paired_gate": paired_summary,
            "elapsed_s": round(total_elapsed, 4),
            "workspace_frozen": True,
        }
        _write_json(self.exam_receipt_path, receipt)

        ledger_rec = {
            "trial_id": trial_id,
            "parent_trial_id": state["verified_anchor"]["trial_id"],
            "timestamp_utc": receipt["opened_at"],
            "verdict": "CHAMBER_C_EXAM",
            "reason": (
                f"one_shot_exam (baseline={mean_base:.6f} -> verified={mean_ver:.6f}, "
                f"gain={mean_base - mean_ver:+.6f})"
            ),
            "metric": receipt["metric"],
            "dev_loss": round(mean_ver, 6),
            "eff_loss": round(mean_ver + mdl_penalty, 6),
            "anchor_loss": round(mean_base, 6),
            "horizon_slope": None,
            "invariants_ok": len(failed_invs) == 0,
            "failed_invariants": failed_invs,
            "ast_nodes": ver_comp.ast_nodes,
            "code_lines": ver_comp.code_lines,
            "elapsed_s": round(total_elapsed, 4),
            "genome_sha256": state["verified_anchor"]["genome_sha256"],
            "hypothesis": f"One-shot Chamber C Exam on {state['verified_anchor']['trial_id']}",
        }
        _append_jsonl(self.ledger_path, ledger_rec)
        _append_tsv(self.root, ledger_rec)
        return receipt

    def export_capsule(
        self,
        *,
        out_path: Path | None = None,
        trial_id: str | None = None,
        allow_unverified: bool = False,
    ) -> dict[str, Any]:
        return export_replication_capsule(
            self,
            out_path=out_path,
            trial_id=trial_id,
            allow_unverified=allow_unverified,
        )

    def verify_capsule(
        self,
        *,
        capsule_path: Path,
        seeds: Sequence[int] | None = None,
        chamber: str = "dev",
        compare_against: str = "parent",
    ) -> dict[str, Any]:
        cfg, _ = self.require_initialized()
        enforce_workspace_chamber_lock(chamber, self.root)
        return verify_replication_capsule(
            capsule_path=capsule_path,
            oracle_script=self.root / cfg["oracle_rel"],
            checks_script=self._checks_path(cfg),
            seeds=seeds,
            chamber=chamber,
            compare_against=compare_against,
            time_budget_s=float(cfg["time_budget_s"]),
        )

    def status(self) -> dict[str, Any]:
        cfg, state = self.require_initialized()
        vault = self._load_or_migrate_vault(state, cfg)
        ledger = load_ledger(self.root)
        laws_check = verify_laws(
            self.root / "laws.md",
            ledger,
            require_predicates=bool(cfg.get("require_law_predicates", False)),
        )
        p_seeds = cfg.get("paired_seeds") or []
        return {
            "target_oracle": cfg["oracle_rel"],
            "mutable_genome": cfg["genome_rel"],
            "checks_script": cfg.get("checks_rel"),
            "selection_mode": "paired_crn" if len(p_seeds) >= 2 else "single_seed",
            "paired_seeds": list(p_seeds),
            "time_budget_s": cfg["time_budget_s"],
            "calibrated": state["calibrated"],
            "sigma_seed": state["sigma_seed"],
            "sigma_paired": self._paired_sigma(state),
            "win_threshold": round(self._win_threshold(cfg, state), 6),
            "dev_anchor": state["dev_anchor"],
            "verified_anchor": {
                k: v for k, v in state["verified_anchor"].items() if k != "holdout_loss"
            },
            "dev_wins_since_audit": state["dev_wins_since_audit"],
            "discards_since_win": int(state.get("discards_since_win", 0)),
            "audit_every_k_wins": cfg["audit_every_k_wins"],
            "holdout_budget_remaining": int(vault.get("budget_remaining", 0)),
            "holdout_budget_total": int(vault.get("budget_total", 32)),
            "exam_opened": bool(state.get("exam_opened", False)),
            "active_lease": state["lease"],
            "total_trials": len(ledger),
            "laws": laws_check,
        }
