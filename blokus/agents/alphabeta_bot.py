"""Phase D opponent — alpha-beta search with configurable difficulty.

One engine, many difficulty levels: every level is just a different config
passed to :func:`algos.alphabeta.search`, plus two post-search weakening knobs
(``eval_noise`` adds Gaussian wobble to root values; ``temperature`` samples
among them instead of taking the best). Nothing here is trained — the ladder in
``PRESETS`` is tuned, not learned, and new levels cost one dict entry.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple

from blokus.search.alphabeta import DEFAULT_WEIGHTS, search
from blokus.core.env_fast import BlokusDuoEnvFast


# Difficulty ladder. Each preset is a kwargs bundle for the engine. Tune
# freely; no retraining is involved.
PRESETS: Dict[str, Dict[str, Any]] = {
    # 2-ply search with the full eval and a whisper of softmax randomness.
    # Depth alone (2 vs Strategist's 3) is the strength gap — a good eval
    # makes even a shallow search comfortably beat the greedy heuristic.
    "apprentice": {
        "depth": 2,
        "top_k": 16,
        "root_top_k": 22,
        "weights": DEFAULT_WEIGHTS,
        "eval_noise": 0.0,
        "temperature": 0.35,
    },
    # 3-ply search, full positional eval, deterministic.
    "strategist": {
        "depth": 3,
        "top_k": 18,
        "root_top_k": 24,
        "weights": DEFAULT_WEIGHTS,
        "eval_noise": 0.0,
        "temperature": 0.0,
    },
    # Iterative deepening within a time budget; goes deep — and exact — in the
    # endgame. The strongest level.
    "grandmaster": {
        "time_budget": 4.0,
        "max_depth": 14,
        "top_k": 24,
        "root_top_k": 32,
        "weights": DEFAULT_WEIGHTS,
        "eval_noise": 0.0,
        "temperature": 0.0,
    },
}


class AlphaBetaBot:
    """Alpha-beta opponent implementing the standard ``choose`` interface."""

    name = "alphabeta"

    def __init__(self, *, depth: Optional[int] = None,
                 time_budget: Optional[float] = None, max_depth: int = 8,
                 top_k: Optional[int] = None, root_top_k: Optional[int] = None,
                 weights: Optional[Dict[str, float]] = None,
                 eval_noise: float = 0.0, temperature: float = 0.0,
                 eval_fn: Optional[Any] = None,
                 seed: int = 0, label: str = "alphabeta") -> None:
        self.depth = depth
        self.time_budget = time_budget
        self.max_depth = max_depth
        self.top_k = top_k
        self.root_top_k = root_top_k
        self.weights = weights if weights is not None else DEFAULT_WEIGHTS
        self.eval_noise = eval_noise
        self.temperature = temperature
        self.eval_fn = eval_fn
        self.rng = random.Random(seed)
        self.name = label
        # Exact root values are only needed when we sample among them.
        self.full_window = (temperature > 0.0) or (eval_noise > 0.0)

    @classmethod
    def from_preset(cls, preset: str, seed: int = 0) -> "AlphaBetaBot":
        if preset not in PRESETS:
            raise ValueError("unknown preset %r" % (preset,))
        return cls(seed=seed, label="alphabeta:" + preset, **PRESETS[preset])

    def choose(self, env: Any, player: int,
               legal: List[Tuple]) -> Optional[Tuple]:
        if not legal:
            return None

        scored = search(
            self._mirror(env), player,
            depth=self.depth, max_depth=self.max_depth,
            time_budget=self.time_budget, weights=self.weights,
            top_k=self.top_k, root_top_k=self.root_top_k,
            full_window=self.full_window, eval_fn=self.eval_fn,
        )
        if not scored:
            return legal[0]

        if self.eval_noise > 0.0:
            scored = [(m, v + self.rng.gauss(0.0, self.eval_noise))
                      for m, v in scored]
            scored.sort(key=lambda t: t[1], reverse=True)

        if self.temperature > 0.0:
            return self._softmax_pick(scored)
        return scored[0][0]

    # ------------------------------------------------------------------ #
    def _mirror(self, env: Any) -> BlokusDuoEnvFast:
        """A fresh fast env mirroring ``env``, searched via make/unmake.

        A new instance per call keeps the bot safe under the threaded game
        server — there is no shared mutable search state.
        """
        e = BlokusDuoEnvFast()
        size = e.size
        e.board = [[int(env.board[y][x]) for x in range(size)]
                   for y in range(size)]
        e.remaining = {0: set(env.remaining[0]), 1: set(env.remaining[1])}
        s0 = sum(1 for row in e.board for v in row if v == 1)
        s1 = sum(1 for row in e.board for v in row if v == 2)
        e.scores = [s0, s1]
        return e

    def _softmax_pick(self, scored: List[Tuple[Tuple, float]]) -> Tuple:
        vals = [v for _, v in scored]
        mx = max(vals)
        weights = [math.exp((v - mx) / self.temperature) for v in vals]
        total = sum(weights)
        r = self.rng.random() * total
        acc = 0.0
        for (move, _), w in zip(scored, weights):
            acc += w
            if r <= acc:
                return move
        return scored[-1][0]
