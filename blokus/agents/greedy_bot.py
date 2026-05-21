"""Greedy Blokus opponent.

Picks the legal move with the most cells (largest piece), tie-breaking by the
number of *new* corner anchors it creates for the player. Random tie-break on
the final equivalence class.

This is a deliberately strong-but-simple non-learning opponent: any RL bot that
can't beat it has not learned anything beyond "more cells = better".
"""

import random
from typing import Any, List, Optional, Tuple


class GreedyLargestBot:
    name = "greedy"

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def _new_anchors(self, env: Any, player: int, cells) -> int:
        own = player + 1
        cell_set = set(cells)
        anchors = 0
        for cx, cy in cells:
            for nx, ny in ((cx - 1, cy - 1), (cx + 1, cy - 1), (cx - 1, cy + 1), (cx + 1, cy + 1)):
                if not env._in_bounds(nx, ny):
                    continue
                if (nx, ny) in cell_set:
                    continue
                if env.board[ny][nx] != 0:
                    continue
                # The diagonal anchor must not be flanked by own edges.
                ok = True
                for ex, ey in ((nx - 1, ny), (nx + 1, ny), (nx, ny - 1), (nx, ny + 1)):
                    if env._in_bounds(ex, ey) and env.board[ey][ex] == own and (ex, ey) not in cell_set:
                        ok = False
                        break
                if ok:
                    anchors += 1
        return anchors

    def choose(self, env: Any, player: int, legal: List[Tuple]) -> Optional[Tuple]:
        if not legal:
            return None
        # Score each move by (cells, new anchors, jitter).
        scored = []
        for mv in legal:
            _pid, _oid, _x, _y, cells = mv
            cells_n = len(cells)
            anchors = self._new_anchors(env, player, cells)
            jitter = self.rng.random()
            scored.append(((cells_n, anchors, jitter), mv))
        scored.sort(key=lambda t: t[0], reverse=True)
        return scored[0][1]
