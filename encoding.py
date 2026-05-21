"""Spatial encoding of a Blokus Duo state for the Phase B/C policy-value net.

Two utilities live here so multiple call sites (training, evaluation, MCTS)
share the same feature format:

- `state_to_planes(env, current_player)` -> `np.float32[C, H, W]` returns the
  11-plane POV-normalised tensor described in the plan.
- `moves_to_tensors(env, moves, max_cells=5)` builds the per-move side-inputs
  used by the policy head: piece-id, orientation, and a list of flat cell
  indices, all padded to `max_cells`.

The plane definitions match across Phase B and Phase C; Phase C only changes
the network width/depth, not the encoding.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

PLANE_COUNT = 11
MAX_CELLS = 5  # largest pentomino
MAX_ORIENTATIONS = 8  # over all 21 pieces
TOTAL_PIECES = 21


def _anchor_mask(env, player: int) -> np.ndarray:
    """Boolean H x W mask of own corner-anchor squares (same definition as
    `env_fast.BlokusDuoEnvFast._anchor_set`)."""
    size = env.size
    out = np.zeros((size, size), dtype=np.float32)
    own = player + 1
    board = env.board
    for y in range(size):
        for x in range(size):
            if board[y][x] != 0:
                continue
            if x > 0 and board[y][x - 1] == own:
                continue
            if x + 1 < size and board[y][x + 1] == own:
                continue
            if y > 0 and board[y - 1][x] == own:
                continue
            if y + 1 < size and board[y + 1][x] == own:
                continue
            if x > 0 and y > 0 and board[y - 1][x - 1] == own:
                out[y, x] = 1.0; continue
            if x + 1 < size and y > 0 and board[y - 1][x + 1] == own:
                out[y, x] = 1.0; continue
            if x > 0 and y + 1 < size and board[y + 1][x - 1] == own:
                out[y, x] = 1.0; continue
            if x + 1 < size and y + 1 < size and board[y + 1][x + 1] == own:
                out[y, x] = 1.0; continue
    return out


def state_to_planes(env, current_player: int) -> np.ndarray:
    """11-plane POV-normalised state encoding.

    Channels:
        0  own stones
        1  opp stones
        2  own anchors (start square if first move yet to be played)
        3  opp anchors
        4  start-square marker (own)
        5  start-square marker (opp)
        6  own pieces remaining (count / 21, broadcast)
        7  opp pieces remaining (count / 21, broadcast)
        8  own remaining cell-area / 89 (broadcast)
        9  opp remaining cell-area / 89 (broadcast)
       10  fraction of total game moves played so far (broadcast)
    """
    size = env.size
    own = current_player + 1
    opp = (1 - current_player) + 1
    board = env.board
    p_own = np.zeros((size, size), dtype=np.float32)
    p_opp = np.zeros((size, size), dtype=np.float32)
    for y in range(size):
        for x in range(size):
            v = board[y][x]
            if v == own:
                p_own[y, x] = 1.0
            elif v == opp:
                p_opp[y, x] = 1.0

    # Anchor sets — own and opp.
    if len(env.remaining[current_player]) == len(env.piece_library):
        own_anchor = np.zeros((size, size), dtype=np.float32)
        sx, sy = env.start_squares[current_player]
        own_anchor[sy, sx] = 1.0
    else:
        own_anchor = _anchor_mask(env, current_player)
    if len(env.remaining[1 - current_player]) == len(env.piece_library):
        opp_anchor = np.zeros((size, size), dtype=np.float32)
        sx, sy = env.start_squares[1 - current_player]
        opp_anchor[sy, sx] = 1.0
    else:
        opp_anchor = _anchor_mask(env, 1 - current_player)

    start_own = np.zeros((size, size), dtype=np.float32)
    start_opp = np.zeros((size, size), dtype=np.float32)
    sx, sy = env.start_squares[current_player]
    start_own[sy, sx] = 1.0
    sx, sy = env.start_squares[1 - current_player]
    start_opp[sy, sx] = 1.0

    # Scalar planes (broadcast).
    PIECE_SIZES = [1, 2, 3, 3, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5]
    TOTAL_CELLS = sum(PIECE_SIZES)  # 89
    own_pieces = len(env.remaining[current_player]) / float(TOTAL_PIECES)
    opp_pieces = len(env.remaining[1 - current_player]) / float(TOTAL_PIECES)
    own_cells = sum(PIECE_SIZES[p] for p in env.remaining[current_player]) / float(TOTAL_CELLS)
    opp_cells = sum(PIECE_SIZES[p] for p in env.remaining[1 - current_player]) / float(TOTAL_CELLS)
    move_frac = min(1.0, env.step_count / 42.0)  # ~2*21 max real moves

    planes = np.stack(
        [
            p_own,
            p_opp,
            own_anchor,
            opp_anchor,
            start_own,
            start_opp,
            np.full((size, size), own_pieces, dtype=np.float32),
            np.full((size, size), opp_pieces, dtype=np.float32),
            np.full((size, size), own_cells, dtype=np.float32),
            np.full((size, size), opp_cells, dtype=np.float32),
            np.full((size, size), move_frac, dtype=np.float32),
        ],
        axis=0,
    )
    assert planes.shape == (PLANE_COUNT, size, size)
    return planes


def moves_to_tensors(
    env,
    moves: List[Tuple],
    max_cells: int = MAX_CELLS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode a list of legal moves into per-move side inputs.

    Returns four ndarrays:
        piece_ids   : int64 [M]
        orient_ids  : int64 [M]
        cell_flat   : int64 [M, max_cells]     (cell flat indices y*W + x; padded with 0)
        cell_count  : int64 [M]                (real # of cells in each move)
    """
    size = env.size
    M = len(moves)
    piece_ids = np.zeros((M,), dtype=np.int64)
    orient_ids = np.zeros((M,), dtype=np.int64)
    cell_flat = np.zeros((M, max_cells), dtype=np.int64)
    cell_count = np.zeros((M,), dtype=np.int64)
    for i, (pid, oid, _x, _y, cells) in enumerate(moves):
        piece_ids[i] = pid
        orient_ids[i] = oid
        k = min(len(cells), max_cells)
        cell_count[i] = k
        for j in range(k):
            cx, cy = cells[j]
            cell_flat[i, j] = cy * size + cx
    return piece_ids, orient_ids, cell_flat, cell_count
