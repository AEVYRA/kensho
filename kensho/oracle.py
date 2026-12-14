"""Read-only Trust Boundary: cryptographic sealing, AST complexity & safety, horizon slope, functional invariants, and isolated three-chamber execution."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

VALID_CHAMBERS = ("dev", "holdout", "exam")

_FORBIDDEN_AST_ATTRS = frozenset({
    "_getframe",
    "currentframe",
    "f_locals",
    "f_globals",
    "f_back",
    "f_code",
    "gi_frame",
    "cr_frame",
})
_FORBIDDEN_AST_MODULES = frozenset({
    "ctypes",
    "inspect",
    "gc",
    "traceback",
    "subprocess",
    "socket",
})
_FORBIDDEN_SUBSTRINGS = (
    "holdout_vault",
    "exam_receipt",
    ".kensho",
)
_SAFE_ENV_KEYS = (
    "PATH",
    "SYSTEMROOT",
    "LANG",
    "LC_ALL",
    "PYTHONPATH",
    "VIRTUAL_ENV",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "CUDA_VISIBLE_DEVICES",
    "AUTORESEARCH_DIR",
    "AUTORESEARCH_PREPARE_SHA256",
    "KENSHO_AUTORESEARCH_CMD",
    "KENSHO_ALLOW_UNSEALED_PREPARE",
)


class OracleTamperError(RuntimeError):
    """Raised fail-closed if any sealed oracle or workspace trust file was modified."""


class GenomeExecutionError(RuntimeError):
    """Raised when the mutable genome fails syntax/safety validation, crashes, or exceeds budget."""


@dataclass(frozen=True)
class ComplexityMetrics:
    ast_nodes: int
    code_lines: int


@dataclass(frozen=True)
class ChamberResult:
    chamber: str
    loss: float
    metric_name: str
    elapsed_s: float
    steps: int
    curve: list[tuple[float, float]]
    horizon_slope: float | None
    diverging_tail: bool
    invariants_ok: bool = True
    failed_invariants: tuple[str, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(131072), b""):
            h.update(chunk)
    return h.hexdigest()


def seal_files(root: Path, relative_paths: list[str]) -> dict[str, str]:
    seals: dict[str, str] = {}
    root_res = root.resolve()
    for rel in sorted(set(relative_paths)):
        target = root / rel
        if target.is_symlink():
            raise OracleTamperError(f"Refusing to seal symlinked oracle file: {rel}")
        resolved = target.resolve()
        if not resolved.is_relative_to(root_res) or not resolved.is_file():
            raise FileNotFoundError(f"Cannot seal missing or out-of-root oracle file: {rel}")
        seals[rel] = sha256_file(resolved)
    return seals


def verify_seal(root: Path, expected_seals: dict[str, str]) -> None:
    if not expected_seals:
        raise OracleTamperError("Empty oracle seal manifest; refusing unverified evaluation.")
    root_res = root.resolve()
    for rel, expected_hash in sorted(expected_seals.items()):
        target = root / rel
        # Check target and every intermediate parent directory under `root` for symlinks
        cur = target
        while True:
            if cur.is_symlink():
                raise OracleTamperError(f"Symlink detected along sealed oracle path: {rel}")
            if cur == root or cur == cur.parent:
                break
            cur = cur.parent
        resolved = target.resolve()
        if not resolved.is_relative_to(root_res) or not resolved.is_file():
            raise OracleTamperError(f"Sealed oracle file missing or outside workspace root: {rel}")
        actual_hash = sha256_file(resolved)
        if actual_hash != expected_hash:
            raise OracleTamperError(
                f"Oracle trust boundary violated for {rel}: expected sha256:{expected_hash[:16]}…, "
                f"got sha256:{actual_hash[:16]}…"
            )


def _audit_genome_ast_safety(tree: ast.AST) -> None:
    """Block stack-frame reflection, GC object-graph scraping, and `.kensho` vault snooping."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in _FORBIDDEN_AST_MODULES:
                    raise GenomeExecutionError(f"Disallowed reflection/process module import in genome: {top}")
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if top in _FORBIDDEN_AST_MODULES:
                raise GenomeExecutionError(f"Disallowed reflection/process module import in genome: {top}")
            for alias in node.names:
                if alias.name in _FORBIDDEN_AST_ATTRS:
                    raise GenomeExecutionError(f"Disallowed frame-introspection symbol in genome: {alias.name}")
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_AST_ATTRS:
                raise GenomeExecutionError(f"Disallowed frame-introspection attribute in genome: {node.attr}")
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_AST_ATTRS:
                raise GenomeExecutionError(f"Disallowed frame-introspection identifier in genome: {node.id}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            sval = node.value.decode("utf-8", errors="ignore") if isinstance(node.value, bytes) else node.value
            for bad in _FORBIDDEN_SUBSTRINGS:
                if bad in sval:
                    raise GenomeExecutionError(f"Genome references protected Kensho vault/metadata token: {bad!r}")


def measure_complexity(genome_path: Path) -> ComplexityMetrics:
    try:
        source = genome_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise GenomeExecutionError(f"Cannot read genome {genome_path}: {exc}") from exc
    try:
        tree = ast.parse(source, filename=str(genome_path))
    except SyntaxError as exc:
        raise GenomeExecutionError(f"SyntaxError in genome line {exc.lineno}: {exc.msg}") from exc

    _audit_genome_ast_safety(tree)

    # Exclude docstrings from AST node bloat so documenting insights is never penalized.
    docstring_nodes = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                docstring_nodes += 2

    ast_nodes = max(1, sum(1 for _ in ast.walk(tree)) - docstring_nodes)
    code_lines = sum(
        1 for ln in source.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    )
    return ComplexityMetrics(ast_nodes=ast_nodes, code_lines=code_lines)


def compute_horizon_slope(
    curve: list[tuple[float, float]],
    *,
    tail_start_fraction: float = 0.35,
    divergence_tolerance: float = 0.015,
) -> tuple[float | None, bool]:
    """Estimate power-law scaling exponent alpha = -d(ln L)/d(ln t) over the budget tail."""
    valid = [
        (float(t), float(loss))
        for t, loss in curve
        if math.isfinite(float(t)) and float(t) > 1e-6 and math.isfinite(float(loss)) and float(loss) > 1e-12
    ]
    if len(valid) < 3:
        return None, False
    valid.sort(key=lambda item: item[0])
    max_t = valid[-1][0]
    tail = [(t, loss) for t, loss in valid if t >= max_t * tail_start_fraction]
    if len(tail) < 3:
        tail = valid[-3:]

    xs = [math.log(t) for t, _ in tail]
    ys = [math.log(loss) for _, loss in tail]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    var_x = sum((x - mean_x) ** 2 for x in xs)
    if var_x <= 1e-12:
        return None, False
    cov_xy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    alpha = -(cov_xy / var_x)
    diverging = alpha < -abs(divergence_tolerance)
    return round(alpha, 6), diverging


def _build_isolated_env(ephemeral_dir: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    for k in _SAFE_ENV_KEYS:
        val = os.environ.get(k)
        if val is not None:
            env[k] = val
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env["HOME"] = str(ephemeral_dir)
    env["TMPDIR"] = str(ephemeral_dir)
    return env


def _parse_invariants(payload: dict[str, Any]) -> tuple[bool, tuple[str, ...]]:
    inv_block = payload.get("invariants")
    failed: list[str] = []
    inv_ok = True

    if isinstance(inv_block, dict):
        raw_failed = inv_block.get("failed") or ()
        if isinstance(raw_failed, (list, tuple)):
            failed.extend(str(item) for item in raw_failed if str(item).strip())
        if "ok" in inv_block and not bool(inv_block["ok"]):
            inv_ok = False
    elif isinstance(inv_block, bool):
        inv_ok = inv_block

    if "invariants_ok" in payload and not bool(payload["invariants_ok"]):
        inv_ok = False
    raw_top_failed = payload.get("failed_invariants")
    if isinstance(raw_top_failed, (list, tuple)):
        for item in raw_top_failed:
            s = str(item).strip()
            if s and s not in failed:
                failed.append(s)

    if failed:
        inv_ok = False
    elif not inv_ok:
        failed.append("unspecified_functional_invariant")
    return inv_ok, tuple(failed)


def run_invariant_checks(
    *,
    checks_script: Path,
    genome_script: Path,
    timeout_s: float = 30.0,
) -> tuple[bool, tuple[str, ...]]:
    """Run an optional sealed functional invariant suite against an isolated copy of `genome_script`."""
    checks_abs = checks_script.resolve()
    with tempfile.TemporaryDirectory(prefix="kensho_chk_") as td:
        tmp = Path(td)
        isolated_genome = tmp / "genome.py"
        shutil.copyfile(genome_script, isolated_genome)
        cmd = [
            sys.executable,
            "-B",
            str(checks_abs),
            "--genome",
            str(isolated_genome),
        ]
        child_env = _build_isolated_env(tmp)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=max(5.0, float(timeout_s)),
                cwd=str(tmp),
                env=child_env,
            )
        except subprocess.TimeoutExpired:
            return False, (f"invariant_checks_timeout_{timeout_s:.1f}s",)

    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if lines:
        try:
            payload = json.loads(lines[-1])
            if isinstance(payload, dict) and ("ok" in payload or "failed" in payload or "invariants" in payload):
                ok_flag, failed = _parse_invariants(
                    {"invariants": payload} if ("ok" in payload or "failed" in payload) else payload
                )
                if proc.returncode != 0 and ok_flag:
                    return False, (f"checks_exit_rc_{proc.returncode}",)
                return ok_flag, failed
        except json.JSONDecodeError:
            pass

    if proc.returncode != 0:
        tail = ((proc.stderr or proc.stdout or "").strip().splitlines() or ["check_failed"])[-1][:200]
        return False, (f"checks_rc_{proc.returncode}:{tail}",)
    return True, ()


def run_chamber(
    *,
    oracle_script: Path,
    genome_script: Path,
    chamber: str,
    seed: int,
    time_budget_s: float,
    timeout_s: float | None = None,
    checks_script: Path | None = None,
) -> ChamberResult:
    if chamber not in VALID_CHAMBERS:
        raise ValueError(f"Unsupported chamber: {chamber!r} (expected one of {VALID_CHAMBERS})")
    # Validate syntax and AST reflection safety before spawning any subprocess
    measure_complexity(genome_script)

    hard_timeout = timeout_s if timeout_s is not None else max(6.0, time_budget_s * 3.0 + 4.0)
    max_wall_envelope = timeout_s if timeout_s is not None else max(4.5, time_budget_s * 2.5 + 2.5)
    oracle_abs = oracle_script.resolve()

    with tempfile.TemporaryDirectory(prefix="kensho_exec_") as td:
        tmp = Path(td)
        isolated_genome = tmp / "genome.py"
        shutil.copyfile(genome_script, isolated_genome)

        cmd = [
            sys.executable,
            "-B",
            str(oracle_abs),
            "--genome",
            str(isolated_genome),
            "--chamber",
            chamber,
            "--seed",
            str(int(seed)),
            "--budget-seconds",
            str(float(time_budget_s)),
        ]
        child_env = _build_isolated_env(tmp)
        started = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=hard_timeout,
                cwd=str(tmp),
                env=child_env,
            )
        except subprocess.TimeoutExpired as exc:
            raise GenomeExecutionError(f"Trial timed out after {hard_timeout:.1f}s") from exc
        wall_elapsed = time.monotonic() - started

    if proc.returncode != 0:
        stderr_tail = (proc.stderr or proc.stdout or "").strip()[-800:]
        raise GenomeExecutionError(f"Genome exited with rc={proc.returncode}: {stderr_tail}")

    if wall_elapsed > max_wall_envelope:
        raise GenomeExecutionError(
            f"Trial wall-clock overrun ({wall_elapsed:.2f}s exceeded envelope {max_wall_envelope:.2f}s "
            f"for budget {time_budget_s:.2f}s)"
        )

    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise GenomeExecutionError("Oracle returned empty output")
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise GenomeExecutionError(f"Malformed oracle JSON output: {lines[-1][:300]}") from exc

    loss = float(payload["loss"])
    if not math.isfinite(loss):
        raise GenomeExecutionError(f"Non-finite loss reported: {loss}")
    raw_curve = payload.get("curve") or []
    curve = [(float(pt[0]), float(pt[1])) for pt in raw_curve if isinstance(pt, (list, tuple)) and len(pt) == 2]
    slope, diverging = compute_horizon_slope(curve)

    inv_ok, failed_invs = _parse_invariants(payload)
    if checks_script is not None:
        ext_ok, ext_failed = run_invariant_checks(
            checks_script=checks_script,
            genome_script=genome_script,
            timeout_s=hard_timeout,
        )
        if not ext_ok:
            inv_ok = False
            merged = list(failed_invs)
            for item in ext_failed:
                if item not in merged:
                    merged.append(item)
            failed_invs = tuple(merged)

    reported_el = float(payload.get("elapsed_s", wall_elapsed))
    effective_elapsed = round(max(reported_el, wall_elapsed) if math.isfinite(reported_el) else wall_elapsed, 4)

    reserved_keys = {
        "loss",
        "metric",
        "elapsed_s",
        "steps",
        "curve",
        "invariants",
        "invariants_ok",
        "failed_invariants",
    }
    return ChamberResult(
        chamber=chamber,
        loss=loss,
        metric_name=str(payload.get("metric", "val_bpb")),
        elapsed_s=effective_elapsed,
        steps=int(payload.get("steps", 0)),
        curve=curve,
        horizon_slope=slope,
        diverging_tail=diverging,
        invariants_ok=inv_ok,
        failed_invariants=failed_invs,
        extra={k: v for k, v in payload.items() if k not in reserved_keys},
    )


def calibrate_noise(
    *,
    oracle_script: Path,
    genome_script: Path,
    seeds: tuple[int, ...] = (11, 29, 47),
    time_budget_s: float,
    checks_script: Path | None = None,
) -> dict[str, Any]:
    if len(seeds) < 2:
        raise ValueError("Noise calibration requires at least 2 distinct seeds")
    losses: list[float] = []
    slopes: list[float] = []
    metric_name = "val_bpb"
    for s in seeds:
        res = run_chamber(
            oracle_script=oracle_script,
            genome_script=genome_script,
            chamber="dev",
            seed=s,
            time_budget_s=time_budget_s,
            checks_script=checks_script,
        )
        losses.append(res.loss)
        metric_name = res.metric_name
        if res.horizon_slope is not None:
            slopes.append(res.horizon_slope)
    sigma = statistics.stdev(losses) if len(losses) >= 2 else 0.0
    return {
        "seeds": list(seeds),
        "losses": [round(x, 6) for x in losses],
        "mean_loss": round(statistics.mean(losses), 6),
        "sigma_seed": round(sigma, 6),
        "mean_slope": round(statistics.mean(slopes), 6) if slopes else None,
        "metric": metric_name,
    }
