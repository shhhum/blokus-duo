"""Alpha-beta search for Blokus Duo — the Phase D engine.

A negamax / alpha-beta searcher over ``BlokusDuoEnvFast``. Strength is a
function of search depth and evaluation quality; the difficulty *levels* are
produced purely by configuration (see ``agents/alphabeta_bot.py``) — nothing
here is trained, so the ladder is stable and tunable.

Design notes
------------
* **Make / unmake**, not deepcopy: a move is applied by stamping its cells onto
  the shared board and popping the piece from ``remaining``; undo reverses it.
  This is what keeps the search fast enough to go several plies deep in pure
  Python.
* **Selective search**: at every internal node the move list is ordered
  (largest pieces / most new anchors first) and truncated to ``top_k``. Blokus
  has a high branching factor; an exhaustive search is neither feasible nor
  necessary. In the endgame the real branching drops below ``top_k`` so the
  search becomes exhaustive there and the outcome is computed exactly.
* **Iterative deepening** with a wall-clock budget powers the top tier: it
  searches depth 1, 2, 3, ... and keeps the last *completed* depth. Because
  endgame branching is small, the same budget reaches far greater depth late
  in the game — the "endgame solver" falls out for free.
* The evaluation function is swappable via ``eval_fn`` so Phase D.2 can drop in
  a learned (NNUE-style) eval without touching the search.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Tuple

Move = Tuple[int, int, int, int, list]

INF = float("inf")
WIN_VALUE = 1_000_000.0

# Default evaluation weights. The mobility term is interpolated between the
# early and late values as the board fills: room to manoeuvre matters most
# while the board is open; raw score differential is what matters once it is
# full.
DEFAULT_WEIGHTS: Dict[str, float] = {
    "score": 1.0,
    "mobility_early": 1.6,
    "mobility_late": 0.25,
}

# Total cells placed (both players) at which the game is treated as fully in
# its endgame phase. Max possible is 178; games typically resolve well before.
_ENDGAME_FILL = 110.0


# --------------------------------------------------------------------------- #
#  make / unmake
# --------------------------------------------------------------------------- #
def make_move(env, player: int, move: Move) -> None:
    """Apply ``move`` for ``player`` in place (stamp cells, drop the piece)."""
    val = player + 1
    board = env.board
    cells = move[4]
    for cx, cy in cells:
        board[cy][cx] = val
    env.remaining[player].discard(move[0])
    env.scores[player] += len(cells)


def unmake_move(env, player: int, move: Move) -> None:
    """Exact inverse of :func:`make_move`."""
    board = env.board
    cells = move[4]
    for cx, cy in cells:
        board[cy][cx] = 0
    env.remaining[player].add(move[0])
    env.scores[player] -= len(cells)


# --------------------------------------------------------------------------- #
#  evaluation
# --------------------------------------------------------------------------- #
def _count_anchors(env) -> Tuple[int, int]:
    """Return ``(anchors_for_p0, anchors_for_p1)`` in a single board pass.

    An anchor for a player is an empty square with no own *edge* neighbour and
    at least one own *corner* neighbour — a square that player could legally
    land a piece-cell on. Mirrors ``BlokusDuoEnvFast._anchor_set``.
    """
    board = env.board
    size = env.size
    a0 = 0
    a1 = 0
    for y in range(size):
        row = board[y]
        rup = board[y - 1] if y > 0 else None
        rdn = board[y + 1] if y + 1 < size else None
        for x in range(size):
            if row[x] != 0:
                continue
            xl = x - 1
            xr = x + 1
            left = row[xl] if xl >= 0 else 0
            right = row[xr] if xr < size else 0
            up = rup[x] if rup is not None else 0
            down = rdn[x] if rdn is not None else 0
            ul = rup[xl] if (rup is not None and xl >= 0) else 0
            ur = rup[xr] if (rup is not None and xr < size) else 0
            dl = rdn[xl] if (rdn is not None and xl >= 0) else 0
            dr = rdn[xr] if (rdn is not None and xr < size) else 0
            if left != 1 and right != 1 and up != 1 and down != 1:
                if ul == 1 or ur == 1 or dl == 1 or dr == 1:
                    a0 += 1
            if left != 2 and right != 2 and up != 2 and down != 2:
                if ul == 2 or ur == 2 or dl == 2 or dr == 2:
                    a1 += 1
    return a0, a1


def evaluate(env, player: int, weights: Dict[str, float]) -> float:
    """Heuristic value of a non-terminal position, from ``player``'s POV."""
    opp = 1 - player
    score_diff = env.scores[player] - env.scores[opp]

    placed = env.scores[0] + env.scores[1]
    phase = placed / _ENDGAME_FILL
    if phase > 1.0:
        phase = 1.0
    w_mob = (weights["mobility_early"] * (1.0 - phase)
             + weights["mobility_late"] * phase)

    value = weights["score"] * score_diff
    if w_mob > 0.05:
        a0, a1 = _count_anchors(env)
        mob = (a0 - a1) if player == 0 else (a1 - a0)
        value += w_mob * mob
    return value


# --------------------------------------------------------------------------- #
#  move ordering
# --------------------------------------------------------------------------- #
def _new_anchor_score(env, player: int, cells) -> int:
    """How many fresh anchors the placement opens up (ordering tiebreak)."""
    own = player + 1
    board = env.board
    size = env.size
    cell_set = set(cells)
    count = 0
    for cx, cy in cells:
        for nx, ny in ((cx - 1, cy - 1), (cx + 1, cy - 1),
                       (cx - 1, cy + 1), (cx + 1, cy + 1)):
            if nx < 0 or nx >= size or ny < 0 or ny >= size:
                continue
            if (nx, ny) in cell_set or board[ny][nx] != 0:
                continue
            flanked = False
            for ex, ey in ((nx - 1, ny), (nx + 1, ny),
                           (nx, ny - 1), (nx, ny + 1)):
                if (0 <= ex < size and 0 <= ey < size
                        and board[ey][ex] == own and (ex, ey) not in cell_set):
                    flanked = True
                    break
            if not flanked:
                count += 1
    return count


def order_moves(env, player: int, moves: List[Move]) -> List[Move]:
    """Best-first ordering: largest pieces, then most new anchors created.

    Good ordering is what makes alpha-beta prune hard, and the same key is a
    sound ``top_k`` truncation criterion for the selective search.
    """
    keyed = []
    for m in moves:
        cells = m[4]
        keyed.append(((len(cells), _new_anchor_score(env, player, cells)), m))
    keyed.sort(key=lambda t: t[0], reverse=True)
    return [m for _, m in keyed]


# --------------------------------------------------------------------------- #
#  search
# --------------------------------------------------------------------------- #
class _Timeout(Exception):
    """Raised inside the search when the wall-clock budget is exhausted."""


class _Ctx:
    """Per-search shared state, threaded through the recursion."""

    __slots__ = ("weights", "top_k", "deadline", "nodes", "eval_fn")

    def __init__(self, weights: Dict[str, float], top_k: Optional[int],
                 deadline: Optional[float], eval_fn: Callable) -> None:
        self.weights = weights
        self.top_k = top_k
        self.deadline = deadline
        self.nodes = 0
        self.eval_fn = eval_fn


def _negamax(ctx: _Ctx, env, player: int, depth: int,
             alpha: float, beta: float) -> float:
    """Negamax value of the position with ``player`` to move, from its POV."""
    ctx.nodes += 1
    if (ctx.deadline is not None and (ctx.nodes & 255) == 0
            and time.time() > ctx.deadline):
        raise _Timeout

    if depth <= 0:
        return ctx.eval_fn(env, player, ctx.weights)

    moves = env.legal_moves(player)
    opp = 1 - player
    if not moves:
        if not env.legal_moves(opp):
            diff = env.scores[player] - env.scores[opp]
            if diff > 0:
                return WIN_VALUE + diff
            if diff < 0:
                return -WIN_VALUE + diff
            return 0.0
        # Forced pass: the opponent moves, depth is not consumed. Two passes in
        # a row is terminal and is caught on the next call, so this cannot loop.
        return -_negamax(ctx, env, opp, depth, -beta, -alpha)

    ordered = order_moves(env, player, moves)
    if ctx.top_k is not None and len(ordered) > ctx.top_k:
        ordered = ordered[:ctx.top_k]

    best = -INF
    for m in ordered:
        make_move(env, player, m)
        val = -_negamax(ctx, env, opp, depth - 1, -beta, -alpha)
        unmake_move(env, player, m)
        if val > best:
            best = val
            if best > alpha:
                alpha = best
                if alpha >= beta:
                    break
    return best


def _search_root(ctx: _Ctx, env, player: int, depth: int,
                 root_top_k: Optional[int],
                 full_window: bool) -> List[Tuple[Move, float]]:
    """One root search at a fixed ``depth``. Returns ``[(move, value), ...]``.

    With ``full_window`` every root move is searched on an open window so the
    returned values are *exact* (needed when the caller samples among them).
    Otherwise the window narrows after the best move is found — faster, and the
    best move plus the top ordering are still correct, but non-best values
    become bounds.
    """
    moves = env.legal_moves(player)
    if not moves:
        return []
    ordered = order_moves(env, player, moves)
    if root_top_k is not None and len(ordered) > root_top_k:
        ordered = ordered[:root_top_k]

    opp = 1 - player
    alpha = -INF
    scored: List[Tuple[Move, float]] = []
    for m in ordered:
        make_move(env, player, m)
        if full_window:
            val = -_negamax(ctx, env, opp, depth - 1, -INF, INF)
        else:
            val = -_negamax(ctx, env, opp, depth - 1, -INF, -alpha)
        unmake_move(env, player, m)
        scored.append((m, val))
        if val > alpha:
            alpha = val
    scored.sort(key=lambda t: t[1], reverse=True)
    return scored


def search(env, player: int, *, depth: Optional[int] = None,
           max_depth: int = 8, time_budget: Optional[float] = None,
           weights: Optional[Dict[str, float]] = None,
           top_k: Optional[int] = None, root_top_k: Optional[int] = None,
           full_window: bool = False,
           eval_fn: Optional[Callable] = None) -> List[Tuple[Move, float]]:
    """Search ``env`` for ``player`` and return ``[(move, value), ...]``.

    Pass ``time_budget`` for iterative deepening up to ``max_depth``; otherwise
    a single fixed-``depth`` search is run. The list is sorted best-first.

    Note: a timed search that hits its budget abandons the in-progress depth
    and the env may be left mid-move — callers must search a throwaway copy.
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS
    if eval_fn is None:
        eval_fn = evaluate

    if time_budget is not None:
        deadline = time.time() + time_budget
        ctx = _Ctx(weights, top_k, deadline, eval_fn)
        best: List[Tuple[Move, float]] = []
        for d in range(1, max_depth + 1):
            # Depth 1 is trivially cheap; never let it be pre-empted so there
            # is always a completed result to fall back on.
            ctx.deadline = None if d == 1 else deadline
            try:
                scored = _search_root(ctx, env, player, d,
                                      root_top_k, full_window)
            except _Timeout:
                break
            if not scored:
                break
            best = scored
            if time.time() >= deadline:
                break
        return best

    ctx = _Ctx(weights, top_k, None, eval_fn)
    return _search_root(ctx, env, player, depth if depth else 1,
                        root_top_k, full_window)
