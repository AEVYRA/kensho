"""Mutable Neural Sequence Genome (`neural_sequence`).

Runs seamlessly on Apple Silicon (`mps`), NVIDIA (`cuda`), or `cpu`.
Edit architecture, causal mixing, positional biases, or optimizer schedule to
minimize `val_bpb` within the fixed wall-clock budget without overfitting Dev.
"""
from __future__ import annotations

from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalByteNet(nn.Module):
    """Compact causal dilated conv + gated residual byte language model."""

    def __init__(self, d_model: int = 64, n_layers: int = 2) -> None:
        super().__init__()
        self.embed = nn.Embedding(256, d_model)
        self.convs = nn.ModuleList(
            [nn.Conv1d(d_model, d_model * 2, kernel_size=3, dilation=2**i) for i in range(n_layers)]
        )
        self.pads = [(3 - 1) * (2**i) for i in range(n_layers)]
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x).transpose(1, 2)  # (B, C, T)
        for conv, pad in zip(self.convs, self.pads):
            z = conv(F.pad(h, (pad, 0)))
            a, b = z.chunk(2, dim=1)
            h = h + F.silu(a) * torch.sigmoid(b)
        out = self.norm(h.transpose(1, 2))
        return self.head(out)


def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    xb: torch.Tensor,
    yb: torch.Tensor,
    step: int,
) -> None:
    optimizer.zero_grad(set_to_none=True)
    logits = model(xb)
    loss = F.cross_entropy(logits.reshape(-1, 256), yb.reshape(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()


def build_experiment(device: str, seed: int) -> dict[str, Any]:
    torch.manual_seed(seed)
    model = CausalByteNet(d_model=64, n_layers=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    return {
        "model": model,
        "optimizer": optimizer,
        "seq_len": 64,
        "batch_size": 32,
        "train_step": train_step,
    }
