"""Portable Replication Capsules for cross-machine scientific verification.

Allows an autonomous discovery made on Machine A (e.g. Linux x86_64) to be packaged
into a self-contained, cryptographically content-addressed JSON capsule and verified
from scratch on Machine B (e.g. macOS Apple Silicon) using live interleaved `AB/BA`
Paired CRN trials and executable Popperian law predicates.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import statistics
import tempfile
from typing import Any, Sequence

from .laws import POSITIVE_VERDICTS, _normalize_trial_view, evaluate_law_predicate, parse_laws
from .oracle import (
    ChamberResult,
    GenomeExecutionError,
    OracleTamperError,
    measure_complexity,
    run_chamber,
    sha256_file,
)
from .stats import evaluate_paired_crn_gate

_STEP_RELATIVE_FIELDS = (
    "paired_lcb",
    "paired_mean_gain",
    "paired_p_value",
    "raw_gain",
    "eff_gain",
    "mdl_penalty",
    "anchor_loss",
)


class CapsuleIntegrityError(RuntimeError):
    """Raised when a Replication Capsule fails SHA-256 content, path, or genome verification."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_sha256(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _platform_fingerprint() -> dict[str, str]:
    """Generic hardware/runtime descriptor with zero private hostnames or paths."""
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
    }


def _validate_plain_filename(name: str, label: str) -> str:
    if (
        not name
        or name in (".", "..")
        or "/" in name
        or "\\" in name
        or Path(name).name != name
    ):
        raise CapsuleIntegrityError(f"Unsafe or non-plain filename in capsule {label}: {name!r}")
    return name


def find_enclosing_workspace(path: Path) -> Path | None:
    """Return workspace root if `path` lies inside an initialized Kensho workspace."""
    cur = path.resolve()
    if cur.is_file():
        cur = cur.parent
    while True:
        if (cur / ".kensho" / "state.json").is_file():
            return cur
        if cur == cur.parent:
            return None
        cur = cur.parent


def enforce_workspace_chamber_lock(chamber: str, *paths: Path) -> None:
    """Block querying `holdout` or `exam` via capsule verification inside any unfrozen workspace."""
    if chamber == "dev":
        return
    for p in paths:
        ws_root = find_enclosing_workspace(p)
        if ws_root is not None:
            state = json.loads((ws_root / ".kensho" / "state.json").read_text(encoding="utf-8"))
            if not bool(state.get("exam_opened", False)):
                raise RuntimeError(
                    f"Refusing `capsule verify --chamber {chamber}` inside active unfrozen workspace {ws_root.name!r}. "
                    f"Use `kensho audit` for Chamber B or permanently freeze via one-shot `kensho exam` first."
                )


def export_replication_capsule(
    ws: Any,
    *,
    out_path: Path | None = None,
    trial_id: str | None = None,
    allow_unverified: bool = False,
) -> dict[str, Any]:
    """Export a self-contained Replication Capsule for a verified or kept discovery."""
    cfg, state = ws.require_initialized()
    seal_doc = json.loads(ws.seal_path.read_text(encoding="utf-8"))
    seals: dict[str, str] = seal_doc.get("files", {})
    ledger: list[dict[str, Any]] = ws.load_ledger()

    rolled_back_trials: set[str] = set()
    for rec in ledger:
        if rec.get("verdict") == "HOLDOUT_ROLLBACK":
            for tid in rec.get("invalidated_trials") or ():
                rolled_back_trials.add(str(tid))

    by_id = {str(r["trial_id"]): r for r in ledger if "trial_id" in r}
    if trial_id is None:
        if int(state.get("dev_wins_since_audit", 0)) > 0 and not allow_unverified:
            raise RuntimeError(
                "Unverified Dev wins exist since last Chamber B audit; run `kensho audit` first "
                "or pass an explicit `--trial-id` / `--allow-unverified`."
            )
        v_id = str(state["verified_anchor"]["trial_id"])
        d_id = str(state["dev_anchor"]["trial_id"])
        trial_id = d_id if (allow_unverified and int(state.get("dev_wins_since_audit", 0)) > 0) else (
            v_id if v_id != "trial-0000" else d_id
        )

    if trial_id not in by_id:
        raise ValueError(f"Unknown trial_id {trial_id!r} in workspace ledger")

    target_rec = by_id[trial_id]
    verdict = str(target_rec.get("verdict", ""))
    if verdict not in POSITIVE_VERDICTS:
        raise ValueError(
            f"Cannot export Replication Capsule for non-accepted trial {trial_id} (verdict={verdict!r})"
        )

    source_dev_id = str(target_rec.get("source_dev_trial") or "")
    if not source_dev_id and verdict == "VERIFIED_ANCHOR":
        promoted = target_rec.get("promoted_trials") or []
        if promoted:
            source_dev_id = str(promoted[-1])

    if trial_id in rolled_back_trials or (source_dev_id and source_dev_id in rolled_back_trials):
        raise ValueError(
            f"Cannot export trial {trial_id}: invalidated by a subsequent HOLDOUT_ROLLBACK"
        )

    cand_sha = str(target_rec.get("genome_sha256") or "")
    cand_source = ws.resolve_snapshot_source(trial_id=trial_id, expected_sha256=cand_sha)
    if _sha256_text(cand_source) != cand_sha:
        raise CapsuleIntegrityError(
            f"Snapshot SHA-256 mismatch for {trial_id}: expected {cand_sha[:16]}…"
        )

    base_rec = by_id.get("trial-0000", ledger[0])
    base_sha = str(base_rec.get("genome_sha256") or "")
    base_source = ws.resolve_snapshot_source(trial_id="trial-0000", expected_sha256=base_sha)

    eff_rec = by_id.get(source_dev_id, target_rec) if source_dev_id else target_rec
    parent_id = str(eff_rec.get("parent_trial_id") or "trial-0000")
    parent_rec = by_id.get(parent_id, base_rec)
    parent_sha = str(parent_rec.get("genome_sha256") or base_sha)
    try:
        parent_source = ws.resolve_snapshot_source(trial_id=parent_id, expected_sha256=parent_sha)
    except FileNotFoundError:
        parent_id = "trial-0000"
        parent_rec = base_rec
        parent_sha = base_sha
        parent_source = base_source

    # Bundle ONLY CONFIRMED laws that cite this exact candidate trial (or its direct source_dev_trial),
    # never earlier intermediate steps from `promoted_trials` whose step-relative deltas belong to older genomes.
    direct_ids = {trial_id}
    if source_dev_id:
        direct_ids.add(source_dev_id)

    laws_list: list[dict[str, Any]] = []
    laws_p = ws.root / "laws.md"
    if laws_p.is_file():
        for entry in parse_laws(laws_p.read_text(encoding="utf-8")):
            if entry.kind == "CONFIRMED" and (direct_ids & set(entry.evidence_trials)):
                pred_str = entry.predicate or ""
                step_rel = any(tok in pred_str for tok in _STEP_RELATIVE_FIELDS)
                laws_list.append(
                    {
                        "kind": entry.kind,
                        "law_id": entry.law_id,
                        "statement": entry.statement,
                        "predicate": entry.predicate,
                        "step_relative": step_rel,
                        "evidence_trials": list(entry.evidence_trials),
                    }
                )

    paired_seeds = list(cfg.get("paired_seeds") or [])
    if len(paired_seeds) < 2:
        s0 = int(cfg.get("default_seed", 11))
        paired_seeds = [s0, s0 + 18, s0 + 36]

    seals_by_name: dict[str, str] = {}
    for rel, digest in sorted(seals.items()):
        bname = _validate_plain_filename(Path(rel).name, "sealed_file")
        if bname in seals_by_name and seals_by_name[bname] != digest:
            raise ValueError(
                f"Ambiguous duplicate basename {bname!r} among sealed files; rename sealed helper scripts uniquely."
            )
        seals_by_name[bname] = digest

    oracle_name = _validate_plain_filename(Path(cfg["oracle_rel"]).name, "oracle_name")
    checks_name = (
        _validate_plain_filename(Path(cfg["checks_rel"]).name, "checks_name")
        if cfg.get("checks_rel")
        else None
    )

    body: dict[str, Any] = {
        "schema": "kensho-replication-capsule/v2",
        "created_at": _utc_now(),
        "origin_platform": _platform_fingerprint(),
        "trial_id": trial_id,
        "source_dev_trial": source_dev_id or trial_id,
        "hypothesis": str(eff_rec.get("hypothesis") or target_rec.get("hypothesis") or ""),
        "metric": str(target_rec.get("metric", "val_bpb")),
        "evaluation_contract": {
            "oracle_name": oracle_name,
            "checks_name": checks_name,
            "oracle_seals_by_name": seals_by_name,
            "time_budget_s": float(cfg["time_budget_s"]),
            "mdl_lambda": float(cfg["mdl_lambda"]),
            "min_improvement": float(cfg["min_improvement"]),
            "paired_alpha": float(cfg.get("paired_alpha", 0.05)),
            "paired_seeds": paired_seeds,
        },
        "genomes": {
            "reference": {
                "role": "baseline_anchor",
                "trial_id": "trial-0000",
                "sha256": base_sha,
                "ast_nodes": int(base_rec.get("ast_nodes", 0)),
                "source": base_source,
            },
            "parent": {
                "role": "parent_anchor",
                "trial_id": parent_id,
                "sha256": parent_sha,
                "ast_nodes": int(parent_rec.get("ast_nodes", 0)),
                "source": parent_source,
            },
            "candidate": {
                "role": "candidate",
                "trial_id": trial_id,
                "sha256": cand_sha,
                "ast_nodes": int(target_rec.get("ast_nodes", 0)),
                "source": cand_source,
            },
        },
        "origin_evidence": {
            "verdict": verdict,
            "baseline_dev_loss": base_rec.get("dev_loss"),
            "parent_dev_loss": parent_rec.get("dev_loss"),
            "candidate_dev_loss": target_rec.get("dev_loss"),
            "paired_gate": eff_rec.get("paired_gate"),
            "laws": laws_list,
        },
    }
    capsule_id = f"sha256:{_canonical_sha256(body)}"
    capsule = {"capsule_id": capsule_id, **body}

    if out_path is None:
        out_path = ws.kdir / "capsules" / f"capsule-{trial_id}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(capsule, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "capsule_id": capsule_id,
        "trial_id": trial_id,
        "path": str(out_path),
        "candidate_sha256": cand_sha,
        "laws_bundled": len(laws_list),
    }


def verify_replication_capsule(
    *,
    capsule_path: Path,
    oracle_script: Path,
    checks_script: Path | None = None,
    seeds: Sequence[int] | None = None,
    chamber: str = "dev",
    compare_against: str = "parent",
    time_budget_s: float | None = None,
) -> dict[str, Any]:
    """Verify a Replication Capsule against a local sealed oracle via interleaved AB/BA CRN."""
    if compare_against not in ("parent", "reference"):
        raise ValueError(f"compare_against must be 'parent' or 'reference', got {compare_against!r}")

    # Enforce Chamber B / Chamber C side-channel lock if called inside an active unfrozen workspace
    enforce_workspace_chamber_lock(chamber, oracle_script, capsule_path)

    capsule = json.loads(capsule_path.read_text(encoding="utf-8"))
    if capsule.get("schema") != "kensho-replication-capsule/v2":
        raise CapsuleIntegrityError(f"Unsupported capsule schema: {capsule.get('schema')!r}")

    claimed_id = str(capsule.get("capsule_id", ""))
    body = {k: v for k, v in capsule.items() if k != "capsule_id"}
    expected_id = f"sha256:{_canonical_sha256(body)}"
    if claimed_id != expected_id:
        raise CapsuleIntegrityError(
            f"Capsule content hash mismatch: claimed {claimed_id}, computed {expected_id}"
        )

    genomes = capsule["genomes"]
    for key in ("reference", "parent", "candidate"):
        g = genomes[key]
        if _sha256_text(g["source"]) != g["sha256"]:
            raise CapsuleIntegrityError(f"Embedded {key} genome SHA-256 mismatch in capsule")

    contract = capsule["evaluation_contract"]
    seals_by_name: dict[str, str] = contract["oracle_seals_by_name"]
    expected_oracle_name = _validate_plain_filename(str(contract["oracle_name"]), "oracle_name")

    if oracle_script.is_symlink():
        raise OracleTamperError(f"Refusing symlinked oracle script: {oracle_script}")
    oracle_script = oracle_script.resolve()
    if not oracle_script.is_file():
        raise FileNotFoundError(f"Oracle script not found: {oracle_script}")
    if oracle_script.name != expected_oracle_name:
        raise OracleTamperError(
            f"Oracle filename {oracle_script.name!r} does not match capsule oracle_name {expected_oracle_name!r}"
        )

    expected_oracle_sha = seals_by_name.get(expected_oracle_name)
    if not expected_oracle_sha:
        raise OracleTamperError(
            f"Oracle filename {expected_oracle_name!r} missing from capsule seals {sorted(seals_by_name)}"
        )
    actual_oracle_sha = sha256_file(oracle_script)
    if actual_oracle_sha != expected_oracle_sha:
        raise OracleTamperError(
            f"Local oracle {oracle_script.name} SHA-256 mismatch vs capsule seal: "
            f"expected {expected_oracle_sha[:16]}…, got {actual_oracle_sha[:16]}…"
        )

    if contract.get("checks_name") is not None:
        chk_name = _validate_plain_filename(str(contract["checks_name"]), "checks_name")
        if checks_script is None:
            candidate_chk = oracle_script.parent / chk_name
            if not candidate_chk.is_symlink() and candidate_chk.resolve().parent == oracle_script.parent and candidate_chk.is_file():
                checks_script = candidate_chk
        if checks_script is None:
            raise OracleTamperError(
                f"Capsule requires sealed invariant check script {chk_name!r}, which is missing"
            )
        if checks_script.is_symlink():
            raise OracleTamperError(f"Refusing symlinked checks script: {checks_script}")
        checks_script = checks_script.resolve()
        if not checks_script.is_file() or checks_script.name != chk_name:
            raise OracleTamperError(
                f"Checks script must exist with filename {chk_name!r}, got {checks_script.name!r}"
            )
        exp_chk_sha = seals_by_name.get(chk_name)
        if not exp_chk_sha or sha256_file(checks_script) != exp_chk_sha:
            raise OracleTamperError(f"Checks script {chk_name} failed SHA-256 verification vs capsule")

    ref_key = "parent" if (
        compare_against == "parent" and genomes["parent"]["sha256"] != genomes["candidate"]["sha256"]
    ) else "reference"
    ref_entry = genomes[ref_key]
    cand_entry = genomes["candidate"]

    eval_seeds = tuple(int(s) for s in (seeds if seeds is not None else contract["paired_seeds"]))
    if len(eval_seeds) < 2:
        raise ValueError("Capsule replication requires at least 2 paired seeds")

    budget = float(time_budget_s if time_budget_s is not None else contract["time_budget_s"])
    bundled_laws = list(capsule["origin_evidence"].get("laws") or ())
    need_aux_parent = (
        ref_key == "reference"
        and genomes["parent"]["sha256"] not in (genomes["reference"]["sha256"], genomes["candidate"]["sha256"])
        and any(
            bool(law.get("step_relative")) or any(tok in str(law.get("predicate") or "") for tok in _STEP_RELATIVE_FIELDS)
            for law in bundled_laws
        )
    )

    with tempfile.TemporaryDirectory(prefix="kensho_capsule_verify_") as td:
        tmp = Path(td)
        ref_p = tmp / "ref_genome.py"
        cand_p = tmp / "cand_genome.py"
        ref_p.write_text(ref_entry["source"], encoding="utf-8")
        cand_p.write_text(cand_entry["source"], encoding="utf-8")

        ref_comp = measure_complexity(ref_p)
        cand_comp = measure_complexity(cand_p)
        mdl_penalty = float(contract["mdl_lambda"]) * max(0, cand_comp.ast_nodes - ref_comp.ast_nodes)

        ref_losses: list[float] = []
        cand_losses: list[float] = []
        aux_parent_losses: list[float] = []
        cand_results: list[ChamberResult] = []
        failed_invs: list[str] = []

        aux_parent_p: Path | None = None
        aux_parent_comp = ref_comp
        if need_aux_parent:
            aux_parent_p = tmp / "parent_genome.py"
            aux_parent_p.write_text(genomes["parent"]["source"], encoding="utf-8")
            aux_parent_comp = measure_complexity(aux_parent_p)

        try:
            for idx, s in enumerate(eval_seeds):
                if idx % 2 == 0:
                    r_res = run_chamber(
                        oracle_script=oracle_script,
                        genome_script=ref_p,
                        chamber=chamber,
                        seed=s,
                        time_budget_s=budget,
                        checks_script=checks_script,
                    )
                    c_res = run_chamber(
                        oracle_script=oracle_script,
                        genome_script=cand_p,
                        chamber=chamber,
                        seed=s,
                        time_budget_s=budget,
                        checks_script=checks_script,
                    )
                else:
                    c_res = run_chamber(
                        oracle_script=oracle_script,
                        genome_script=cand_p,
                        chamber=chamber,
                        seed=s,
                        time_budget_s=budget,
                        checks_script=checks_script,
                    )
                    r_res = run_chamber(
                        oracle_script=oracle_script,
                        genome_script=ref_p,
                        chamber=chamber,
                        seed=s,
                        time_budget_s=budget,
                        checks_script=checks_script,
                    )
                if aux_parent_p is not None:
                    p_res = run_chamber(
                        oracle_script=oracle_script,
                        genome_script=aux_parent_p,
                        chamber=chamber,
                        seed=s,
                        time_budget_s=budget,
                        checks_script=checks_script,
                    )
                    aux_parent_losses.append(p_res.loss)
                ref_losses.append(r_res.loss)
                cand_losses.append(c_res.loss)
                cand_results.append(c_res)
                if not c_res.invariants_ok:
                    for item in c_res.failed_invariants:
                        if item not in failed_invs:
                            failed_invs.append(item)
        except GenomeExecutionError as exc:
            receipt_body = {
                "schema": "kensho-replication-receipt/v2",
                "verified_at": _utc_now(),
                "capsule_id": claimed_id,
                "trial_id": capsule["trial_id"],
                "verifier_platform": _platform_fingerprint(),
                "chamber": chamber,
                "compared_against": ref_entry["trial_id"],
                "status": "CRASHED_ON_TARGET",
                "reason": str(exc),
                "replicated": False,
            }
            return {"receipt_id": f"sha256:{_canonical_sha256(receipt_body)}", **receipt_body}

    gate = evaluate_paired_crn_gate(
        seeds=eval_seeds,
        anchor_losses=ref_losses,
        candidate_losses=cand_losses,
        mdl_penalty=mdl_penalty,
        min_improvement=float(contract["min_improvement"]),
        alpha=float(contract.get("paired_alpha", 0.05)),
    )

    mean_cand = statistics.mean(cand_losses)
    mean_ref = statistics.mean(ref_losses)
    slopes = [r.horizon_slope for r in cand_results if r.horizon_slope is not None]
    mean_slope = round(statistics.mean(slopes), 6) if slopes else None
    any_diverging = any(r.diverging_tail for r in cand_results)

    base_loss_val = (
        mean_ref
        if ref_key == "reference"
        else float(capsule["origin_evidence"].get("baseline_dev_loss") or mean_ref)
    )
    rep_trial_rec = {
        "trial_id": capsule["trial_id"],
        "verdict": "KEPT" if (not failed_invs and gate.passed) else ("BROKEN_INVARIANT" if failed_invs else "DISCARDED"),
        "reason": gate.reason,
        "metric": capsule["metric"],
        "dev_loss": round(mean_cand, 6),
        "eff_loss": round(mean_cand + mdl_penalty, 6),
        "anchor_loss": round(mean_ref, 6),
        "mdl_penalty": round(mdl_penalty, 6),
        "horizon_slope": mean_slope,
        "diverging_tail": any_diverging,
        "ast_nodes": cand_comp.ast_nodes,
        "code_lines": cand_comp.code_lines,
        "elapsed_s": round(sum(r.elapsed_s for r in cand_results) / len(cand_results), 4),
        "steps": int(statistics.mean(r.steps for r in cand_results)),
        "invariants_ok": len(failed_invs) == 0,
        "failed_invariants": failed_invs,
        "paired_gate": asdict(gate),
    }
    base_rec_stub = {
        "trial_id": "trial-0000",
        "verdict": "BASELINE",
        "metric": capsule["metric"],
        "dev_loss": round(base_loss_val, 6),
        "eff_loss": round(base_loss_val, 6),
        "anchor_loss": round(base_loss_val, 6),
        "ast_nodes": int(genomes["reference"].get("ast_nodes", ref_comp.ast_nodes)),
    }
    t_view_ref = _normalize_trial_view(rep_trial_rec, base_rec_stub)
    b_view = _normalize_trial_view(base_rec_stub, base_rec_stub)

    t_view_step = t_view_ref
    if aux_parent_losses:
        step_mdl = float(contract["mdl_lambda"]) * max(0, cand_comp.ast_nodes - aux_parent_comp.ast_nodes)
        step_gate = evaluate_paired_crn_gate(
            seeds=eval_seeds,
            anchor_losses=aux_parent_losses,
            candidate_losses=cand_losses,
            mdl_penalty=step_mdl,
            min_improvement=float(contract["min_improvement"]),
            alpha=float(contract.get("paired_alpha", 0.05)),
        )
        mean_aux_p = statistics.mean(aux_parent_losses)
        step_rec = {
            **rep_trial_rec,
            "eff_loss": round(mean_cand + step_mdl, 6),
            "anchor_loss": round(mean_aux_p, 6),
            "mdl_penalty": round(step_mdl, 6),
            "paired_gate": asdict(step_gate),
        }
        t_view_step = _normalize_trial_view(step_rec, base_rec_stub)

    law_checks: list[dict[str, Any]] = []
    all_laws_ok = True
    for law in bundled_laws:
        pred = law.get("predicate")
        if not pred:
            law_checks.append({"law_id": law["law_id"], "predicate": None, "ok": True})
            continue
        is_step_rel = bool(law.get("step_relative")) or any(tok in pred for tok in _STEP_RELATIVE_FIELDS)
        view_for_law = t_view_step if is_step_rel else t_view_ref
        ok = evaluate_law_predicate(pred, view_for_law, b_view)
        if not ok:
            all_laws_ok = False
        law_checks.append({"law_id": law["law_id"], "predicate": pred, "ok": ok})

    if failed_invs:
        status = "INVARIANT_BROKEN"
        replicated = False
    elif not gate.passed:
        status = "EFFECT_VANISHED"
        replicated = False
    elif not all_laws_ok:
        status = "LAW_PREDICATE_FAILED"
        replicated = False
    else:
        status = "REPLICATED"
        replicated = True

    origin_cand_loss = capsule["origin_evidence"].get("candidate_dev_loss")
    cross_machine_drift = (
        round(mean_cand - float(origin_cand_loss), 6) if origin_cand_loss is not None else None
    )

    receipt_body = {
        "schema": "kensho-replication-receipt/v2",
        "verified_at": _utc_now(),
        "capsule_id": claimed_id,
        "trial_id": capsule["trial_id"],
        "origin_platform": capsule["origin_platform"],
        "verifier_platform": _platform_fingerprint(),
        "chamber": chamber,
        "compared_against": ref_entry["trial_id"],
        "seeds": list(eval_seeds),
        "status": status,
        "replicated": replicated,
        "candidate_mean_loss": round(mean_cand, 6),
        "reference_mean_loss": round(mean_ref, 6),
        "cross_machine_loss_drift": cross_machine_drift,
        "invariants_ok": len(failed_invs) == 0,
        "failed_invariants": failed_invs,
        "paired_gate": asdict(gate),
        "law_checks": law_checks,
    }
    return {"receipt_id": f"sha256:{_canonical_sha256(receipt_body)}", **receipt_body}
