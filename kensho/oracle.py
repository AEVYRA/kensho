"""Read-only Trust Boundary: cryptographic sealing, AST complexity, horizon slope, and two-chamber execution."""
from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


class OracleTamperError(RuntimeError):
    """Raised fail-closed if any sealed oracle file was modified after initialization."""


class GenomeExecutionError(RuntimeError):
    """Raised when the mutable genome fails syntax validation, crashes, or times out."""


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
    extra: dict[str, Any]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(131072), b""):
            h.update(chunk)
    return h.hexdigest()


def seal_files(root: Path, relative_paths: list[str]) -> dict[str, str]:
    seals: dict[str, str] = {}
    for rel in sorted(set(relative_paths)):
        target = (root / rel).resolve()
        if not target.is_file():
            raise FileNotFoundError(f"Cannot seal missing oracle file: {rel}")
        seals[rel] = sha256_file(target)
    return seals


def verify_seal(root: Path, expected_seals: dict[str, str]) -> None:
    if not expected_seals:
        raise OracleTamperError("Empty oracle seal manifest; refusing unverified evaluation.")
    for rel, expected_hash in sorted(expected_seals.items()):
        target = root / rel
        if target.is_symlink() or not target.is_file():
            raise OracleTamperError(f"Sealed oracle file missing or replaced by symlink: {rel}")
        actual_hash = sha256_file(target)
        if actual_hash != expected_hash:
            raise OracleTamperError(
                f"Oracle trust boundary violated for {rel}: expected sha256:{expected_hash[:16]}…, "
                f"got sha256:{actual_hash[:16]}…"
            )


def measure_complexity(genome_path: Path) -> ComplexityMetrics:
    try:
        source = genome_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise GenomeExecutionError(f"Cannot read genome {genome_path}: {exc}") from exc
    try:
        tree = ast.parse(source, filename=str(genome_path))
    except SyntaxError as exc:
        raise GenomeExecutionError(f"SyntaxError in genome line {exc.lineno}: {exc.msg}") from exc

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
    """Estimate power-law scaling exponent alpha = -d(ln L)/d(ln t) over the budget tail.

    alpha > 0 indicates continued loss decay on the tail; alpha < -divergence_tolerance
    flags short-horizon divergence or overfitting within the training window.
    """
    valid = [(float(t), float(loss)) for t, loss in curve if t > 1e-6 and loss > 1e-12 and math.isfinite(loss)]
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


def run_chamber(
    *,
    oracle_script: Path,
    genome_script: Path,
    chamber: str,
    seed: int,
    time_budget_s: float,
    timeout_s: float | None = None,
) -> ChamberResult:
    if chamber not in ("dev", "holdout"):
        raise ValueError(f"Unsupported chamber: {chamber}")
    hard_timeout = timeout_s if timeout_s is not None else max(15.0, time_budget_s * 3.0 + 10.0)
    cmd = [
        sys.executable,
        "-B",
        str(oracle_script),
        "--genome",
        str(genome_script),
        "--chamber",
        chamber,
        "--seed",
        str(int(seed)),
        "--budget-seconds",
        str(float(time_budget_s)),
    ]
    child_env = dict(os.environ)
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"
    started = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=hard_timeout,
            cwd=str(oracle_script.parent),
            env=child_env,
        )
    except subprocess.TimeoutExpired as exc:
        raise GenomeExecutionError(f"Trial timed out after {hard_timeout:.1f}s") from exc

    wall_elapsed = time.monotonic() - started
    if proc.returncode != 0:
        stderr_tail = (proc.stderr or proc.stdout or "").strip()[-800:]
        raise GenomeExecutionError(f"Genome exited with rc={proc.returncode}: {stderr_tail}")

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
    return ChamberResult(
        chamber=chamber,
        loss=loss,
        metric_name=str(payload.get("metric", "val_bpb")),
        elapsed_s=round(float(payload.get("elapsed_s", wall_elapsed)), 4),
        steps=int(payload.get("steps", 0)),
        curve=curve,
        horizon_slope=slope,
        diverging_tail=diverging,
        extra={k: v for k, v in payload.items() if k not in {"loss", "metric", "elapsed_s", "steps", "curve"}},
    )


def calibrate_noise(
    *,
    oracle_script: Path,
    genome_script: Path,
    seeds: tuple[int, ...] = (11, 29, 47),
    time_budget_s: float,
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
