#!/usr/bin/env python3
"""Read-Only Sealed Oracle for `neural_sequence` (PyTorch: Apple Silicon MPS / CUDA / CPU).

Trains a causal byte-level neural model defined in `genome.py` within a strict
wall-clock silicon budget and evaluates cross-entropy in representation-invariant
bits-per-byte (`val_bpb = loss_nats / ln(2)`).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

LN2 = math.log(2.0)


def _require_torch() -> Any:
    try:
        import torch  # type: ignore
        return torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for `neural_sequence`. Install via `pip install -e '.[neural]'`."
        ) from exc


def _select_device(torch: Any) -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _make_sequence_bytes(split: str, length: int) -> bytes:
    salt = int.from_bytes(hashlib.sha256(f"kensho-neural-v1:{split}".encode()).digest()[:8], "big")
    rng = random.Random(salt)
    motifs_by_split = {
        "train": (
            b"state = (0.75 * state + 0.25 * signal) -> emit(anchor)\n",
            b"law[CONFIRMED]: causal_horizon_slope > 0 implies stable tail decay.\n",
            b'{"op":"step","chamber":"dev","bpb":2.418,"ok":true}\n',
            b"for k in range(16): acc ^= (acc << 3) + k\n",
        ),
        "dev": (
            b"state = (0.80 * state + 0.20 * impulse) -> emit(probe)\n",
            b"law[CONFIRMED]: minimum_description_length guards against bloat.\n",
            b'{"op":"eval","chamber":"dev","bpb":2.105,"ok":true}\n',
            b"for m in range(24): acc ^= (acc << 2) + m\n",
        ),
        "holdout": (
            b"state = (0.70 * state + 0.30 * residue) -> emit(verified)\n",
            b"law[FALSIFIED]: memorization regresses sealed holdout chamber.\n",
            b'{"op":"audit","chamber":"holdout","bpb":2.088,"ok":true}\n',
            b"for j in range(32): acc ^= (acc << 1) + j\n",
        ),
        "exam": (
            b"state = (0.65 * state + 0.35 * witness) -> emit(exam_sealed)\n",
            b"law[CONFIRMED]: paired_crn eliminates common seed variance.\n",
            b'{"op":"exam","chamber":"exam","bpb":1.994,"ok":true}\n',
            b"for n in range(40): acc ^= (acc << 2) + n\n",
        ),
    }
    motifs = motifs_by_split[split]
    buf = bytearray()
    while len(buf) < length:
        m = bytearray(rng.choice(motifs))
        # Deterministic structured jitter
        pos = rng.randrange(len(m))
        if 48 <= m[pos] <= 57:
            m[pos] = 48 + rng.randrange(10)
        buf.extend(m)
    return bytes(buf[:length])


def _load_genome(genome_path: Path) -> Any:
    saved_argv = list(sys.argv)
    saved_main = sys.modules.pop("__main__", None)
    try:
        sys.argv = ["genome.py"]
        spec = importlib.util.spec_from_file_location("kensho_neural_genome", str(genome_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load genome {genome_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["kensho_neural_genome"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.argv = saved_argv
        if saved_main is not None:
            sys.modules["__main__"] = saved_main


def _eval_bpb(torch: Any, model: Any, tensor_1d: Any, seq_len: int, batch_size: int) -> float:
    import torch.nn.functional as F  # type: ignore

    model.eval()
    total_nats = 0.0
    total_tokens = 0
    n_avail = int(tensor_1d.size(0)) - 1
    if n_avail <= 0:
        return 8.0
    eff_seq = min(seq_len, n_avail)
    starts = list(range(0, n_avail - eff_seq + 1, eff_seq))
    covered = len(starts) * eff_seq
    with torch.no_grad():
        for i in range(0, len(starts), batch_size):
            batch_starts = starts[i : i + batch_size]
            xs = torch.stack([tensor_1d[s : s + eff_seq] for s in batch_starts])
            ys = torch.stack([tensor_1d[s + 1 : s + eff_seq + 1] for s in batch_starts])
            logits = model(xs)
            if logits.shape != (xs.size(0), eff_seq, 256):
                raise ValueError(f"Expected logits shape {(xs.size(0), eff_seq, 256)}, got {tuple(logits.shape)}")
            loss_nats = F.cross_entropy(logits.reshape(-1, 256), ys.reshape(-1), reduction="sum")
            total_nats += float(loss_nats.item())
            total_tokens += int(ys.numel())
        # Score any remainder tail tokens so 100% of bytes [1..N-1] are evaluated (prevents seq_len slicing hacks)
        if covered < n_avail:
            rem = n_avail - covered
            s_tail = n_avail - eff_seq
            x_tail = tensor_1d[s_tail : s_tail + eff_seq].unsqueeze(0)
            y_tail = tensor_1d[s_tail + 1 : s_tail + eff_seq + 1]
            logits_tail = model(x_tail)
            if logits_tail.shape != (1, eff_seq, 256):
                raise ValueError(f"Expected logits shape {(1, eff_seq, 256)}, got {tuple(logits_tail.shape)}")
            loss_tail = F.cross_entropy(logits_tail[0, -rem:, :], y_tail[-rem:], reduction="sum")
            total_nats += float(loss_tail.item())
            total_tokens += rem
    return (total_nats / max(1, total_tokens)) / LN2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genome", type=Path, required=True)
    ap.add_argument("--chamber", choices=("dev", "holdout", "exam"), required=True)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--budget-seconds", type=float, default=10.0)
    args = ap.parse_args()

    torch = _require_torch()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = _select_device(torch)

    train_raw = _make_sequence_bytes("train", 65_536)
    probe_raw = train_raw[-4_096:]
    fit_raw = train_raw[:-4_096]
    fit_t = torch.tensor(list(fit_raw), dtype=torch.long, device=device)
    probe_t = torch.tensor(list(probe_raw), dtype=torch.long, device=device)

    t0 = time.monotonic()
    mod = _load_genome(args.genome.resolve())
    runner = mod.build_experiment(device=device, seed=args.seed)
    model = runner["model"]
    optimizer = runner["optimizer"]
    seq_len = int(runner.get("seq_len", 64))
    batch_size = int(runner.get("batch_size", 32))
    if not (8 <= seq_len <= 512):
        raise ValueError(f"seq_len must lie in [8, 512] to preserve evaluation integrity, got {seq_len}")
    if not (1 <= batch_size <= 256):
        raise ValueError(f"batch_size must lie in [1, 256], got {batch_size}")
    step_fn = runner["train_step"]

    eval_raw = _make_sequence_bytes(args.chamber, 12_288)
    eval_t = torch.tensor(list(eval_raw), dtype=torch.long, device=device)

    train_budget = max(0.3, float(args.budget_seconds) * 0.80)
    checkpoints = [train_budget * f for f in (0.20, 0.40, 0.60, 0.80, 1.00)]
    ckpt_idx = 0
    curve: list[list[float]] = []

    steps = 0
    max_offset = max(1, fit_t.size(0) - seq_len - 2)
    rng = random.Random(args.seed)

    while True:
        elapsed = time.monotonic() - t0
        if elapsed >= train_budget:
            break
        model.train()
        offsets = [rng.randrange(0, max_offset) for _ in range(batch_size)]
        xb = torch.stack([fit_t[o : o + seq_len] for o in offsets])
        yb = torch.stack([fit_t[o + 1 : o + seq_len + 1] for o in offsets])
        step_fn(model, optimizer, xb, yb, steps)
        steps += 1

        elapsed = time.monotonic() - t0
        if ckpt_idx < len(checkpoints) and elapsed >= checkpoints[ckpt_idx]:
            p_bpb = _eval_bpb(torch, model, probe_t, seq_len=seq_len, batch_size=batch_size)
            curve.append([round(elapsed, 4), round(p_bpb, 6)])
            ckpt_idx += 1

    val_bpb = _eval_bpb(torch, model, eval_t, seq_len=seq_len, batch_size=batch_size)
    total_elapsed = time.monotonic() - t0
    print(
        json.dumps(
            {
                "metric": "val_bpb",
                "loss": round(val_bpb, 6),
                "steps": steps,
                "elapsed_s": round(total_elapsed, 4),
                "device": device,
                "curve": curve,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
