"""Evaluation network for the Phase D.2 learned eval.

A small MLP that scores a board position — its predicted final score margin,
normalised to [-1, 1]. Trained by :mod:`blokus.training.train_eval` on
self-play data, then exported to a plain numpy ``.npz`` so that search-time
inference (:mod:`blokus.search.nnue`) never touches torch on the hot path.
"""

from __future__ import annotations

import torch
import torch.nn as nn

# Input is the flattened blokus.core.encoding.state_to_planes encoding:
# 11 planes of 14x14.
INPUT_DIM = 11 * 14 * 14
HIDDEN1 = 256
HIDDEN2 = 64


class EvalNet(nn.Module):
    """MLP value head: flattened board planes -> scalar value in (-1, 1)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUT_DIM, HIDDEN1), nn.ReLU(),
            nn.Linear(HIDDEN1, HIDDEN2), nn.ReLU(),
            nn.Linear(HIDDEN2, 1),
        )

    def forward(self, x):
        # x: (batch, INPUT_DIM) -> (batch,) value in (-1, 1)
        return torch.tanh(self.net(x)).squeeze(-1)


def export_npz(model: "EvalNet", path: str) -> None:
    """Write the trained weights as a torch-free numpy archive.

    Keys are ``w1, b1, w2, b2, w3, b3`` — the three linear layers in order.
    Weights stay in torch's ``(out, in)`` layout; the numpy inference path
    transposes them once at load time.
    """
    import numpy as np

    linears = [m for m in model.net if isinstance(m, nn.Linear)]
    arrays = {}
    for i, lin in enumerate(linears, start=1):
        arrays["w%d" % i] = lin.weight.detach().cpu().numpy().astype("float32")
        arrays["b%d" % i] = lin.bias.detach().cpu().numpy().astype("float32")
    np.savez(path, **arrays)
