"""Search-time inference for the Phase D.2 learned evaluation — pure numpy.

Loads the exported eval-net weights and exposes an ``eval_fn`` compatible with
:func:`blokus.search.alphabeta.search`. No torch is imported here: the search
calls this at every leaf, so inference is just a couple of numpy matmuls.
"""

from __future__ import annotations

import os
from typing import Callable, Optional

import numpy as np

from blokus.core.encoding import state_to_planes

# The trained weights ship alongside this module (committed, ~2 MB).
DEFAULT_WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "nnue_weights.npz")


class NNUEval:
    """Numpy MLP forward pass: a board position -> value in (-1, 1)."""

    def __init__(self, weights_path: str = DEFAULT_WEIGHTS) -> None:
        blob = np.load(weights_path)
        # torch Linear weights are (out, in); transpose once for `x @ w`.
        self.w1 = np.ascontiguousarray(blob["w1"].T, dtype=np.float32)
        self.b1 = blob["b1"].astype(np.float32)
        self.w2 = np.ascontiguousarray(blob["w2"].T, dtype=np.float32)
        self.b2 = blob["b2"].astype(np.float32)
        self.w3 = np.ascontiguousarray(blob["w3"].T, dtype=np.float32)
        self.b3 = blob["b3"].astype(np.float32)

    def value(self, env, player: int) -> float:
        x = state_to_planes(env, player).reshape(-1).astype(np.float32)
        h1 = np.maximum(0.0, x @ self.w1 + self.b1)
        h2 = np.maximum(0.0, h1 @ self.w2 + self.b2)
        return np.tanh(h2 @ self.w3 + self.b3).item()


def weights_available(weights_path: Optional[str] = None) -> bool:
    """True if a trained weights file exists (the catalog checks this)."""
    return os.path.exists(weights_path or DEFAULT_WEIGHTS)


def make_eval_fn(weights_path: Optional[str] = None) -> Callable:
    """An ``eval_fn(env, player, weights)`` for the search, backed by the net.

    The hand-eval ``weights`` argument is accepted for signature compatibility
    with :mod:`blokus.search.alphabeta` and ignored — the net carries its own.
    """
    net = NNUEval(weights_path or DEFAULT_WEIGHTS)

    def eval_fn(env, player, weights):
        return net.value(env, player)

    return eval_fn
