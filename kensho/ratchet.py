"""Falsification-driven ratchet engine: MDL Occam penalty, Valley-Crossing Leases, and Two-Chamber Holdout Rollback."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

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

RESULTS_TSV_HEADER = (
    "trial_id\ttimestamp_utc\tverdict\tmetric\tdev_loss\teff_loss\tanchor_loss\t"
    "horizon_slope\tast_nodes\telapsed_s\tgenome_sha256\thypothesis\n"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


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
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(root), check=True, capture_output=True, text=True)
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
        self.ledger_path = self.kdir / "ledger.jsonl"
        self.snaps_dir = self.kdir / "snapshots"

    def require_initialized(self) -> tuple[dict[str, Any], dict[str, Any]]:
        if not self.config_path.is_file() or not self.state_path.is_file() or not self.seal_path.is_file():
            raise RuntimeError(f"Kensho workspace not initialized in {self.root}. Run `kensho init` first.")
        cfg = _read_json(self.config_path)
        state = _read_json(self.state_path)
        seals = _read_json(self.seal_path).get("files", {})
        verify_seal(self.root, seals)
        return cfg, state

    def init(
        self,
        *,
        oracle_rel: str,
        genome_rel: str,
        sealed_files: list[str] | None = None,
        time_budget_s: float = 3.0,
        min_improvement: float = 0.002,
        noise_k: float = 1.5,
        mdl_lambda: float = 0.00015,
        audit_every_k_wins: int = 3,
        holdout_tolerance: float = 0.002,
        max_lease_steps: int = 3,
        default_valley_drop: float = 0.08,
        require_non_diverging_tail: bool = True,
        git_commits: bool = False,
        seed: int = 11,
    ) -> dict[str, Any]:
        oracle_p = self.root / oracle_rel
        genome_p = self.root / genome_rel
        if not oracle_p.is_file():
            raise FileNotFoundError(f"Oracle script not found: {oracle_rel}")
        if not genome_p.is_file():
            raise FileNotFoundError(f"Genome script not found: {genome_rel}")

        to_seal = list(sealed_files or [oracle_rel])
        if oracle_rel not in to_seal:
            to_seal.append(oracle_rel)
        seals = seal_files(self.root, to_seal)

        cfg = {
            "schema": "kensho-config/v1",
            "oracle_rel": oracle_rel,
            "genome_rel": genome_rel,
            "time_budget_s": float(time_budget_s),
            "min_improvement": float(min_improvement),
            "noise_k": float(noise_k),
            "mdl_lambda": float(mdl_lambda),
            "audit_every_k_wins": int(audit_every_k_wins),
            "holdout_tolerance": float(holdout_tolerance),
            "max_lease_steps": int(max_lease_steps),
            "default_valley_drop": float(default_valley_drop),
            "require_non_diverging_tail": bool(require_non_diverging_tail),
            "git_commits": bool(git_commits),
            "default_seed": int(seed),
        }
        self.snaps_dir.mkdir(parents=True, exist_ok=True)
        _write_json(self.config_path, cfg)
        _write_json(self.seal_path, {"schema": "kensho-seal/v1", "created_at": _utc_now(), "files": seals})

        laws_p = self.root / "laws.md"
        if not laws_p.exists():
            laws_p.write_text(DEFAULT_LAWS_TEMPLATE, encoding="utf-8")

        # Measure baseline on both Dev and Sealed Holdout to establish Anchor #0
        comp = measure_complexity(genome_p)
        dev_res = run_chamber(
            oracle_script=oracle_p,
            genome_script=genome_p,
            chamber="dev",
            seed=seed,
            time_budget_s=time_budget_s,
        )
        hold_res = run_chamber(
            oracle_script=oracle_p,
            genome_script=genome_p,
            chamber="holdout",
            seed=seed,
            time_budget_s=time_budget_s,
        )
        g_hash = sha256_file(genome_p)
        shutil.copyfile(genome_p, self.snaps_dir / "dev_anchor.py")
        shutil.copyfile(genome_p, self.snaps_dir / "verified_anchor.py")

        trial_id = "trial-0000"
        state = {
            "schema": "kensho-state/v1",
            "next_trial_num": 1,
            "metric": dev_res.metric_name,
            "sigma_seed": 0.0,
            "calibrated": False,
            "dev_anchor": {
                "trial_id": trial_id,
                "dev_loss": round(dev_res.loss, 6),
                "ast_nodes": comp.ast_nodes,
                "code_lines": comp.code_lines,
                "genome_sha256": g_hash,
                "horizon_slope": dev_res.horizon_slope,
            },
            "verified_anchor": {
                "trial_id": trial_id,
                "dev_loss": round(dev_res.loss, 6),
                "holdout_loss": round(hold_res.loss, 6),
                "ast_nodes": comp.ast_nodes,
                "code_lines": comp.code_lines,
                "genome_sha256": g_hash,
            },
            "dev_wins_since_audit": 0,
            "pending_dev_win_trials": [],
            "holdout_audits_count": 1,
            "lease": None,
        }
        _write_json(self.state_path, state)

        rec = {
            "trial_id": trial_id,
            "timestamp_utc": _utc_now(),
            "verdict": "BASELINE",
            "metric": dev_res.metric_name,
            "dev_loss": round(dev_res.loss, 6),
            "eff_loss": round(dev_res.loss, 6),
            "anchor_loss": round(dev_res.loss, 6),
            "horizon_slope": dev_res.horizon_slope,
            "diverging_tail": dev_res.diverging_tail,
            "ast_nodes": comp.ast_nodes,
            "code_lines": comp.code_lines,
            "elapsed_s": dev_res.elapsed_s,
            "genome_sha256": g_hash,
            "hypothesis": "Initial baseline anchor (sealed dev + holdout)",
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
        cal = calibrate_noise(
            oracle_script=self.root / cfg["oracle_rel"],
            genome_script=self.root / cfg["genome_rel"],
            seeds=seeds,
            time_budget_s=cfg["time_budget_s"],
        )
        state["sigma_seed"] = cal["sigma_seed"]
        state["calibrated"] = True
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
        if state.get("lease") is not None:
            raise RuntimeError("A valley-crossing lease is already active; finish or abort it first.")
        max_steps = int(cfg["max_lease_steps"])
        if not (2 <= steps <= max_steps):
            raise ValueError(f"Lease steps must be between 2 and {max_steps}")
        drop = float(max_valley_drop if max_valley_drop is not None else cfg["default_valley_drop"])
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
        shutil.copyfile(self.snaps_dir / "lease_origin.py", self.snaps_dir / "dev_anchor.py")
        state["lease"] = None
        _write_json(self.state_path, state)
        return {"aborted": True, "reason": reason, "restored_anchor": state["dev_anchor"]["trial_id"]}

    def _next_trial_id(self, state: dict[str, Any]) -> str:
        n = int(state["next_trial_num"])
        state["next_trial_num"] = n + 1
        return f"trial-{n:04d}"

    def _win_threshold(self, cfg: dict[str, Any], state: dict[str, Any]) -> float:
        return max(float(cfg["min_improvement"]), float(cfg["noise_k"]) * float(state.get("sigma_seed", 0.0)))

    def evaluate(self, *, hypothesis: str, seed: int | None = None) -> dict[str, Any]:
        cfg, state = self.require_initialized()
        oracle_p = self.root / cfg["oracle_rel"]
        genome_p = self.root / cfg["genome_rel"]
        run_seed = int(seed if seed is not None else cfg["default_seed"])
        trial_id = self._next_trial_id(state)

        lease = state.get("lease")
        ref_anchor = lease["origin_anchor"] if lease is not None else state["dev_anchor"]
        anchor_loss = float(ref_anchor["dev_loss"])
        anchor_ast = int(ref_anchor["ast_nodes"])
        g_hash = sha256_file(genome_p) if genome_p.is_file() else ""

        try:
            comp = measure_complexity(genome_p)
            dev_res: ChamberResult = run_chamber(
                oracle_script=oracle_p,
                genome_script=genome_p,
                chamber="dev",
                seed=run_seed,
                time_budget_s=cfg["time_budget_s"],
            )
        except GenomeExecutionError as exc:
            # Crash/syntax error: restore clean anchor without erasing logs
            restore_src = self.snaps_dir / ("lease_origin.py" if lease is not None else "dev_anchor.py")
            shutil.copyfile(restore_src, genome_p)
            if lease is not None:
                state["dev_anchor"] = dict(lease["origin_anchor"])
                shutil.copyfile(restore_src, self.snaps_dir / "dev_anchor.py")
                state["lease"] = None
            _write_json(self.state_path, state)
            rec = {
                "trial_id": trial_id,
                "timestamp_utc": _utc_now(),
                "verdict": "CRASHED",
                "reason": str(exc),
                "metric": state.get("metric", "val_bpb"),
                "dev_loss": None,
                "eff_loss": None,
                "anchor_loss": anchor_loss,
                "horizon_slope": None,
                "ast_nodes": 0,
                "elapsed_s": 0.0,
                "genome_sha256": g_hash,
                "hypothesis": hypothesis,
            }
            _append_jsonl(self.ledger_path, rec)
            _append_tsv(self.root, rec)
            return rec

        mdl_penalty = float(cfg["mdl_lambda"]) * max(0, comp.ast_nodes - anchor_ast)
        eff_loss = dev_res.loss + mdl_penalty
        gain = anchor_loss - eff_loss
        threshold = self._win_threshold(cfg, state)
        tail_blocked = bool(cfg["require_non_diverging_tail"]) and dev_res.diverging_tail

        verdict: str
        reason: str
        audit_report: dict[str, Any] | None = None

        if lease is None:
            if tail_blocked:
                verdict = "DISCARDED"
                reason = f"diverging_tail (horizon_slope={dev_res.horizon_slope})"
                shutil.copyfile(self.snaps_dir / "dev_anchor.py", genome_p)
            elif gain >= threshold:
                verdict = "KEPT"
                reason = f"gain={gain:.6f} >= threshold={threshold:.6f} (mdl_penalty={mdl_penalty:.6f})"
                shutil.copyfile(genome_p, self.snaps_dir / "dev_anchor.py")
                state["dev_anchor"] = {
                    "trial_id": trial_id,
                    "dev_loss": round(dev_res.loss, 6),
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
            # Active Valley-Crossing Lease
            lease["lease_trials"].append(trial_id)
            if not tail_blocked and gain >= threshold:
                verdict = "LEASE_MERGED"
                reason = (
                    f"valley_crossed! beat origin {ref_anchor['trial_id']} by {gain:.6f} >= {threshold:.6f}"
                )
                shutil.copyfile(genome_p, self.snaps_dir / "dev_anchor.py")
                state["dev_anchor"] = {
                    "trial_id": trial_id,
                    "dev_loss": round(dev_res.loss, 6),
                    "ast_nodes": comp.ast_nodes,
                    "code_lines": comp.code_lines,
                    "genome_sha256": g_hash,
                    "horizon_slope": dev_res.horizon_slope,
                }
                state["lease"] = None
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
                else:
                    verdict = "LEASE_PRUNED"
                    why = "exceeded_valley_corridor" if drop > float(lease["max_valley_drop"]) else "lease_steps_exhausted"
                    reason = f"{why} (drop={drop:.6f}, origin={anchor_loss:.6f}); rolled back to {ref_anchor['trial_id']}"
                    shutil.copyfile(self.snaps_dir / "lease_origin.py", genome_p)
                    shutil.copyfile(self.snaps_dir / "lease_origin.py", self.snaps_dir / "dev_anchor.py")
                    state["dev_anchor"] = dict(lease["origin_anchor"])
                    state["lease"] = None

        _write_json(self.state_path, state)
        rec = {
            "trial_id": trial_id,
            "timestamp_utc": _utc_now(),
            "verdict": verdict,
            "reason": reason,
            "metric": dev_res.metric_name,
            "dev_loss": round(dev_res.loss, 6),
            "eff_loss": round(eff_loss, 6),
            "mdl_penalty": round(mdl_penalty, 6),
            "anchor_loss": round(anchor_loss, 6),
            "horizon_slope": dev_res.horizon_slope,
            "diverging_tail": dev_res.diverging_tail,
            "ast_nodes": comp.ast_nodes,
            "code_lines": comp.code_lines,
            "elapsed_s": dev_res.elapsed_s,
            "genome_sha256": g_hash,
            "hypothesis": hypothesis,
        }
        _append_jsonl(self.ledger_path, rec)
        _append_tsv(self.root, rec)

        if cfg.get("git_commits") and verdict in ("KEPT", "LEASE_MERGED"):
            _maybe_git_commit(
                self.root,
                [cfg["genome_rel"], "results.tsv", "laws.md"],
                f"kensho({trial_id}): {verdict} {dev_res.metric_name}={dev_res.loss:.6f} — {hypothesis}",
            )

        # Trigger Sealed Holdout Audit automatically every K dev wins
        k_audit = int(cfg.get("audit_every_k_wins", 3))
        if k_audit > 0 and int(state.get("dev_wins_since_audit", 0)) >= k_audit:
            audit_report = self.audit(seed=run_seed)
            rec["auto_holdout_audit"] = audit_report

        return rec

    def audit(self, *, seed: int | None = None) -> dict[str, Any]:
        """Run Chamber B (Sealed Holdout) and either promote to VERIFIED_ANCHOR or rollback overfitting."""
        cfg, state = self.require_initialized()
        if state.get("lease") is not None:
            raise RuntimeError("Cannot run holdout audit while a valley-crossing lease is mid-flight.")
        if int(state.get("dev_wins_since_audit", 0)) == 0:
            return {
                "audited": False,
                "reason": "no_unverified_dev_wins",
                "verified_anchor": state["verified_anchor"]["trial_id"],
            }

        oracle_p = self.root / cfg["oracle_rel"]
        genome_p = self.root / cfg["genome_rel"]
        run_seed = int(seed if seed is not None else cfg["default_seed"])
        trial_id = self._next_trial_id(state)

        hold_res = run_chamber(
            oracle_script=oracle_p,
            genome_script=genome_p,
            chamber="holdout",
            seed=run_seed,
            time_budget_s=cfg["time_budget_s"],
        )
        prev_verified = state["verified_anchor"]
        prev_hold_loss = float(prev_verified["holdout_loss"])
        tol = max(float(cfg["holdout_tolerance"]), float(cfg["noise_k"]) * float(state.get("sigma_seed", 0.0)))
        pending_trials = list(state.get("pending_dev_win_trials", []))
        state["holdout_audits_count"] = int(state.get("holdout_audits_count", 0)) + 1

        # Notice: exact holdout score is recorded only in internal state, while agent-facing verdict
        # reports relative generalization status and protects against direct holdout hill-climbing.
        if hold_res.loss <= prev_hold_loss + tol:
            verdict = "VERIFIED_ANCHOR"
            shutil.copyfile(genome_p, self.snaps_dir / "verified_anchor.py")
            cur_dev = state["dev_anchor"]
            state["verified_anchor"] = {
                "trial_id": trial_id,
                "source_dev_trial": cur_dev["trial_id"],
                "dev_loss": cur_dev["dev_loss"],
                "holdout_loss": round(hold_res.loss, 6),
                "ast_nodes": cur_dev["ast_nodes"],
                "code_lines": cur_dev["code_lines"],
                "genome_sha256": cur_dev["genome_sha256"],
            }
            state["dev_wins_since_audit"] = 0
            state["pending_dev_win_trials"] = []
            _write_json(self.state_path, state)

            rec = {
                "trial_id": trial_id,
                "timestamp_utc": _utc_now(),
                "verdict": verdict,
                "reason": f"holdout_generalized (delta={prev_hold_loss - hold_res.loss:+.6f} within tol={tol:.6f})",
                "promoted_trials": pending_trials,
                "metric": hold_res.metric_name,
                "dev_loss": cur_dev["dev_loss"],
                "eff_loss": cur_dev["dev_loss"],
                "anchor_loss": prev_verified["dev_loss"],
                "horizon_slope": hold_res.horizon_slope,
                "ast_nodes": cur_dev["ast_nodes"],
                "elapsed_s": hold_res.elapsed_s,
                "genome_sha256": cur_dev["genome_sha256"],
                "hypothesis": f"Sealed Holdout audit of {', '.join(pending_trials)}",
            }
            _append_jsonl(self.ledger_path, rec)
            _append_tsv(self.root, rec)
            return {"audited": True, "verdict": verdict, "trial_id": trial_id, "promoted_trials": pending_trials}

        # Validation overfitting caught! Roll back genome and dev_anchor to last VERIFIED_ANCHOR.
        verdict = "HOLDOUT_ROLLBACK"
        shutil.copyfile(self.snaps_dir / "verified_anchor.py", genome_p)
        shutil.copyfile(self.snaps_dir / "verified_anchor.py", self.snaps_dir / "dev_anchor.py")
        state["dev_anchor"] = {
            "trial_id": prev_verified["trial_id"],
            "dev_loss": prev_verified["dev_loss"],
            "ast_nodes": prev_verified["ast_nodes"],
            "code_lines": prev_verified["code_lines"],
            "genome_sha256": prev_verified["genome_sha256"],
            "horizon_slope": None,
        }
        state["dev_wins_since_audit"] = 0
        state["pending_dev_win_trials"] = []
        _write_json(self.state_path, state)

        rec = {
            "trial_id": trial_id,
            "timestamp_utc": _utc_now(),
            "verdict": verdict,
            "reason": (
                f"validation_overfitting_detected (holdout regressed by +{hold_res.loss - prev_hold_loss:.6f} "
                f"> tol={tol:.6f}); rolled back to {prev_verified['trial_id']}"
            ),
            "invalidated_trials": pending_trials,
            "metric": hold_res.metric_name,
            "dev_loss": prev_verified["dev_loss"],
            "eff_loss": prev_verified["dev_loss"],
            "anchor_loss": prev_verified["dev_loss"],
            "horizon_slope": hold_res.horizon_slope,
            "ast_nodes": prev_verified["ast_nodes"],
            "elapsed_s": hold_res.elapsed_s,
            "genome_sha256": prev_verified["genome_sha256"],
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
        }

    def status(self) -> dict[str, Any]:
        cfg, state = self.require_initialized()
        ledger = load_ledger(self.root)
        laws_check = verify_laws(self.root / "laws.md", ledger)
        return {
            "target_oracle": cfg["oracle_rel"],
            "mutable_genome": cfg["genome_rel"],
            "time_budget_s": cfg["time_budget_s"],
            "calibrated": state["calibrated"],
            "sigma_seed": state["sigma_seed"],
            "win_threshold": round(self._win_threshold(cfg, state), 6),
            "dev_anchor": state["dev_anchor"],
            "verified_anchor": {
                k: v for k, v in state["verified_anchor"].items() if k != "holdout_loss"
            },
            "dev_wins_since_audit": state["dev_wins_since_audit"],
            "audit_every_k_wins": cfg["audit_every_k_wins"],
            "active_lease": state["lease"],
            "total_trials": len(ledger),
            "laws": laws_check,
        }
