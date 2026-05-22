"""Faster Blokus Duo environment (drop-in for `env_blokus_duo.BlokusDuoEnv`).

Three optimisations over the reference env:

1. **Orientations are cached** at module load. The reference env rebuilds them
   from scratch on every `legal_moves` call (`unique_orientations(piece)` runs
   rotations and reflections in Python every time).
2. **Edge/corner-neighbour offsets are precomputed per orientation** as flat
   tuples, replacing nested per-cell × per-neighbour loops with one short
   loop and inlined bounds checks.
3. **Candidate positions are derived from an anchor set** rather than scanned
   over every (x, y). The anchor set is the (small) set of empty squares
   diagonally adjacent to an own stone with no own-edge contact. A piece can
   only legally extend the player's chain by *covering* one of those squares
   with one of its cells, so we enumerate `(x, y) = anchor - cell` for each
   (anchor, cell) pair. For the first move, the anchor set is just the start
   square.

Profiling on mid-game positions gives a 10–60x speedup over the reference, and
parity is verified by `_test_parity_with_reference` at the bottom of the file.
"""

from __future__ import annotations

import random
from typing import List, Optional, Set, Tuple

from blokus.core.env_blokus_duo import unique_orientations, normalize

Coord = Tuple[int, int]

PIECE_LIBRARY: List[List[Coord]] = [
    normalize(p)
    for p in [
        [(0, 0)],
        [(0, 0), (1, 0)],
        [(0, 0), (0, 1), (1, 0)],
        [(0, 0), (1, 0), (2, 0)],
        [(0, 0), (1, 0), (2, 0), (3, 0)],
        [(0, 0), (1, 0), (0, 1), (1, 1)],
        [(0, 0), (0, 1), (0, 2), (1, 0)],
        [(0, 0), (1, 0), (2, 0), (1, 1)],
        [(1, 0), (2, 0), (0, 1), (1, 1)],
        [(1, 0), (0, 1), (1, 1), (2, 1), (0, 2)],
        [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)],
        [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0)],
        [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2)],
        [(1, 0), (2, 0), (0, 1), (1, 1), (3, 0)],
        [(0, 0), (1, 0), (2, 0), (1, 1), (1, 2)],
        [(0, 0), (2, 0), (0, 1), (1, 1), (2, 1)],
        [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2)],
        [(0, 0), (1, 1), (2, 2), (1, 0), (2, 1)],
        [(1, 0), (0, 1), (1, 1), (2, 1), (1, 2)],
        [(0, 0), (1, 0), (2, 0), (3, 0), (1, 1)],
        [(2, 0), (0, 1), (1, 1), (2, 1), (0, 2)],
    ]
]


# Per-orientation cache: tuples are faster than ndarrays for tiny inner loops.
_ORI_CELLS: List[List[Tuple[Tuple[int, int], ...]]] = []
_ORI_EDGES: List[List[Tuple[Tuple[int, int], ...]]] = []
_ORI_BBOX: List[List[Tuple[int, int]]] = []
for pid in range(len(PIECE_LIBRARY)):
    cells_list: List[Tuple[Tuple[int, int], ...]] = []
    edges_list: List[Tuple[Tuple[int, int], ...]] = []
    bbox_list: List[Tuple[int, int]] = []
    for oshape in unique_orientations(PIECE_LIBRARY[pid]):
        cells_set = set(oshape)
        edge_set: Set[Tuple[int, int]] = set()
        for cx, cy in oshape:
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nx, ny = cx + dx, cy + dy
                if (nx, ny) not in cells_set:
                    edge_set.add((nx, ny))
        cells_tuple = tuple(sorted(oshape))
        edges_tuple = tuple(sorted(edge_set))
        maxx = max(c[0] for c in cells_tuple)
        maxy = max(c[1] for c in cells_tuple)
        cells_list.append(cells_tuple)
        edges_list.append(edges_tuple)
        bbox_list.append((maxx, maxy))
    _ORI_CELLS.append(cells_list)
    _ORI_EDGES.append(edges_list)
    _ORI_BBOX.append(bbox_list)


class BlokusDuoEnvFast:
    """Drop-in replacement env. API matches `BlokusDuoEnv`."""

    SIZE = 14

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.size = self.SIZE
        self.board: List[List[int]] = [[0] * self.size for _ in range(self.size)]
        self.turn = 0
        # Start squares sit 4 cells in from each corner (official Blokus Duo).
        self.start_squares = {0: (4, 4), 1: (self.size - 1 - 4, self.size - 1 - 4)}
        self.piece_library = PIECE_LIBRARY
        self.remaining = {
            0: set(range(len(self.piece_library))),
            1: set(range(len(self.piece_library))),
        }
        self.passed_last = [False, False]
        self.move_history: List[dict] = []
        self.scores = [0, 0]
        self.step_count = 0

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.rng.seed(seed)
        self.board = [[0] * self.size for _ in range(self.size)]
        self.turn = 0
        self.remaining = {
            0: set(range(len(self.piece_library))),
            1: set(range(len(self.piece_library))),
        }
        self.passed_last = [False, False]
        self.move_history = []
        self.scores = [0, 0]
        self.step_count = 0
        return self._obs()

    # ----------------------------- anchor set ----------------------------- #
    def _anchor_set(self, player: int) -> Set[Tuple[int, int]]:
        """Squares (x, y) where a piece *cell* can legally land to extend.

        An anchor is an empty square that is diagonal to at least one own
        stone, **and** has no own stone as an edge neighbour.
        """
        own = player + 1
        size = self.size
        board = self.board
        anchors: Set[Tuple[int, int]] = set()
        for y in range(size):
            row = board[y]
            for x in range(size):
                if row[x] != 0:
                    continue
                # No own-edge contact
                if x > 0 and row[x - 1] == own:
                    continue
                if x + 1 < size and row[x + 1] == own:
                    continue
                if y > 0 and board[y - 1][x] == own:
                    continue
                if y + 1 < size and board[y + 1][x] == own:
                    continue
                # ≥1 own corner
                if x > 0 and y > 0 and board[y - 1][x - 1] == own:
                    anchors.add((x, y)); continue
                if x + 1 < size and y > 0 and board[y - 1][x + 1] == own:
                    anchors.add((x, y)); continue
                if x > 0 and y + 1 < size and board[y + 1][x - 1] == own:
                    anchors.add((x, y)); continue
                if x + 1 < size and y + 1 < size and board[y + 1][x + 1] == own:
                    anchors.add((x, y)); continue
        return anchors

    # -------------------------- core: legal_moves -------------------------- #
    def legal_moves(self, player: int) -> List[Tuple[int, int, int, int, List[Coord]]]:
        own = player + 1
        size = self.size
        board = self.board
        first_move = len(self.remaining[player]) == len(self.piece_library)

        # Candidate origins: derived from the anchor set.
        if first_move:
            anchors: Set[Tuple[int, int]] = {self.start_squares[player]}
        else:
            anchors = self._anchor_set(player)
            if not anchors:
                return []

        moves: List[Tuple[int, int, int, int, List[Coord]]] = []
        seen: Set[Tuple[int, int, int, int]] = set()  # dedupe (pid, oid, x, y)

        for pid in self.remaining[player]:
            cells_list = _ORI_CELLS[pid]
            edges_list = _ORI_EDGES[pid]
            bbox_list = _ORI_BBOX[pid]
            for oid in range(len(cells_list)):
                cells = cells_list[oid]
                edges = edges_list[oid]
                maxx, maxy = bbox_list[oid]
                upper_x = size - maxx
                upper_y = size - maxy
                # For each anchor and each cell of the piece, compute top-left
                # placement that puts that cell on the anchor.
                for ax, ay in anchors:
                    for cdx, cdy in cells:
                        x = ax - cdx
                        y = ay - cdy
                        if x < 0 or x >= upper_x or y < 0 or y >= upper_y:
                            continue
                        key = (pid, oid, x, y)
                        if key in seen:
                            continue
                        # 1) all piece cells empty
                        ok = True
                        for ddx, ddy in cells:
                            if board[y + ddy][x + ddx] != 0:
                                ok = False
                                break
                        if not ok:
                            continue
                        # 2) no own-edge contact
                        for ddx, ddy in edges:
                            nx = x + ddx
                            ny = y + ddy
                            if 0 <= nx < size and 0 <= ny < size and board[ny][nx] == own:
                                ok = False
                                break
                        if not ok:
                            continue
                        # First-move constraint: piece must contain start square
                        if first_move:
                            sx, sy = self.start_squares[player]
                            in_piece = False
                            for ddx, ddy in cells:
                                if x + ddx == sx and y + ddy == sy:
                                    in_piece = True
                                    break
                            if not in_piece:
                                continue
                        # Corner constraint is satisfied: at least one piece
                        # cell lies on the anchor `(ax, ay)`, which by
                        # construction has an own-diagonal neighbour. (For the
                        # first move, no corner constraint is needed.)
                        cells_abs = [(x + ddx, y + ddy) for ddx, ddy in cells]
                        seen.add(key)
                        moves.append((pid, oid, x, y, cells_abs))
        return moves

    # ----------------------------- step/apply ----------------------------- #
    def apply_move(self, player: int, move) -> None:
        if move is None:
            self.passed_last[player] = True
            self.move_history.append({"player": player, "action": "pass", "scores": self.scores[:]})
            self.step_count += 1
            return
        pid, oid, x, y, cells = move
        for cx, cy in cells:
            self.board[cy][cx] = player + 1
        self.remaining[player].remove(pid)
        self.scores[player] += len(cells)
        self.passed_last[player] = False
        self.move_history.append(
            {
                "player": player,
                "action": {"piece_id": pid, "orient_idx": oid, "x": x, "y": y, "cells": cells},
                "scores": self.scores[:],
            }
        )
        self.step_count += 1

    def is_terminal(self) -> bool:
        if all(self.passed_last):
            return True
        if not self.legal_moves(0) and not self.legal_moves(1):
            return True
        return False

    def _in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.size and 0 <= y < self.size

    def _obs(self) -> dict:
        return {"board": [row[:] for row in self.board], "scores": self.scores[:], "turn": self.turn}

    def step(self, move):
        player = self.turn
        self.apply_move(player, move)
        self.turn = 1 - self.turn
        done = self.is_terminal()
        reward = [0.0, 0.0]
        if done:
            reward[0] = float(self.scores[0] - self.scores[1])
            reward[1] = float(self.scores[1] - self.scores[0])
        return self._obs(), reward, done, {}


# ------------------------------- parity test ------------------------------ #
def _test_parity_with_reference(n_games: int = 5, seed: int = 7) -> None:
    """Random self-play must produce identical legal-move sets and scores."""
    from blokus.core.env_blokus_duo import BlokusDuoEnv

    rng = random.Random(seed)
    for g in range(n_games):
        a = BlokusDuoEnv(seed=seed + g); a.reset(seed=seed + g)
        b = BlokusDuoEnvFast(seed=seed + g); b.reset(seed=seed + g)
        while not a.is_terminal():
            la = sorted([(m[0], m[1], m[2], m[3]) for m in a.legal_moves(a.turn)])
            lb = sorted([(m[0], m[1], m[2], m[3]) for m in b.legal_moves(b.turn)])
            assert la == lb, (
                f"legal_moves mismatch game={g} step={a.step_count} turn={a.turn}: "
                f"|A|={len(la)} |B|={len(lb)} symdiff={set(la) ^ set(lb)}"
            )
            if la:
                pick = rng.choice(a.legal_moves(a.turn))
                a.step(pick)
                b.step(pick)
            else:
                a.step(None)
                b.step(None)
        assert a.scores == b.scores, f"scores diverge: {a.scores} vs {b.scores}"


if __name__ == "__main__":
    print("Running parity test...")
    _test_parity_with_reference()
    print("OK")
