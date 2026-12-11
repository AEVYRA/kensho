#!/usr/bin/env python3
"""External Bridge Oracle for `karpathy/autoresearch` (`nanochat` single-GPU pretraining).

Clean-room adapter: zero code from `autoresearch` is vendored in Kensho.
Point `AUTORESEARCH_DIR` at an existing `karpathy/autoresearch` checkout:
  1. Verifies `$AUTORESEARCH_DIR/prepare.py` exists (and matches optional
     `AUTORESEARCH_PREPARE_SHA256` environment seal).
  2. Copies the mutable `genome.py` onto `$AUTORESEARCH_DIR/train.py`.
  3. Runs `uv run train.py` (or `KENSHO_AUTORESEARCH_CMD`) with `KENSHO_CHAMBER=dev|holdout`,
     `KENSHO_SEED`, and `KENSHO_BUDGET_SECONDS`.
  4. Parses `val_bpb:` and training step trajectories to emit Kensho's sealed JSON contract.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

VAL_BPB_RE = re.compile(r"^val_bpb:\s*([0-9]+(?:\.[0-9]+)?)", re.MULTILINE)
STEP_LOSS_RE = re.compile(
    r"step\s+(\d+).*?(?:loss|bpb)[:=]\s*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(131072), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genome", type=Path, required=True)
    ap.add_argument("--chamber", choices=("dev", "holdout"), required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget-seconds", type=float, default=300.0)
    args = ap.parse_args()

    env_dir = os.environ.get("AUTORESEARCH_DIR", "").strip()
    if not env_dir:
        raise RuntimeError(
            "Set AUTORESEARCH_DIR=/path/to/autoresearch before running the `nanochat_bridge` target."
        )
    ar_root = Path(env_dir).expanduser().resolve()
    prepare_py = ar_root / "prepare.py"
    train_py = ar_root / "train.py"
    if not prepare_py.is_file():
        raise FileNotFoundError(f"Missing prepare.py in AUTORESEARCH_DIR ({ar_root})")

    expected_prep_sha = os.environ.get("AUTORESEARCH_PREPARE_SHA256", "").strip()
    actual_prep_sha = _sha256(prepare_py)
    if expected_prep_sha and actual_prep_sha != expected_prep_sha:
        raise RuntimeError(
            f"AUTORESEARCH prepare.py hash mismatch: expected {expected_prep_sha}, got {actual_prep_sha}"
        )

    shutil.copyfile(args.genome.resolve(), train_py)

    cmd_str = os.environ.get("KENSHO_AUTORESEARCH_CMD", "uv run train.py")
    cmd = cmd_str.split()
    child_env = dict(os.environ)
    child_env["KENSHO_CHAMBER"] = args.chamber
    child_env["KENSHO_SEED"] = str(args.seed)
    child_env["KENSHO_BUDGET_SECONDS"] = str(args.budget_seconds)

    t0 = time.monotonic()
    hard_timeout = max(60.0, float(args.budget_seconds) * 2.0 + 120.0)
    proc = subprocess.run(
        cmd,
        cwd=str(ar_root),
        env=child_env,
        capture_output=True,
        text=True,
        timeout=hard_timeout,
    )
    elapsed = time.monotonic() - t0
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        sys.stderr.write(combined[-1500:])
        return proc.returncode

    m = VAL_BPB_RE.search(combined)
    if not m:
        raise RuntimeError("Could not find `val_bpb: <float>` in autoresearch train.py output.")
    val_bpb = float(m.group(1))

    matches = STEP_LOSS_RE.findall(combined)
    curve: list[list[float]] = []
    total_steps = 0
    if matches:
        total_steps = int(matches[-1][0])
        n_pts = len(matches)
        stride = max(1, n_pts // 12)
        for idx in range(0, n_pts, stride):
            step_num = int(matches[idx][0])
            loss_val = float(matches[idx][1])
            approx_t = max(1e-3, elapsed * ((idx + 1) / n_pts))
            curve.append([round(approx_t, 4), round(loss_val, 6)])

    print(
        json.dumps(
            {
                "metric": "val_bpb",
                "loss": round(val_bpb, 6),
                "steps": total_steps,
                "elapsed_s": round(elapsed, 4),
                "prepare_sha256": actual_prep_sha,
                "curve": curve,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
