"""Mobility-greedy Blokus opponent.

A one-ply heuristic, deliberately sharper than :class:`GreedyLargestBot`. Among
the largest pieces it can place, it picks the move that best serves *mobility*:

* maximise its own **anchor count** — empty squares where it could still
  legally extend (an own-diagonal contact with no own-edge contact);
* minimise the **opponent's** anchor count — deny their room;
* gentle tie-breakers pull toward the board centre and toward the opponent's
  start square.

It carries no search and no learning, yet it is a genuinely tough baseline:
maximising your own room while strangling the opponent's is most of what wins
Blokus Duo. It is the reference opponent used to stress-test the search ladder
(see the README's analysis of the search engine's effective depth).

The anchor scan is self-contained — it touches only ``env.board`` and
``env.size`` — so the bot works against either environment implementation
(the reference :class:`BlokusDuoEnv` or the fast :class:`BlokusDuoEnvFast`).
"""

import random
from typing import Any, List, Optional, Tuple

# Heuristic weights: own room is worth roughly twice the opponent's loss; the
# positional pulls are gentle tie-breakers; a whisper of jitter breaks ties.
_W_OWN = 6.0
_W_OPP = 3.0
_W_CENTER = 1.7
_W_ENEMY = 0.55
_JITTER = 0.4
_CENTER = 6.5   # centre of the 14x14 board


def _anchor_count(board: List[List[int]], size: int, player: int) -> int:
    """Number of legal *anchors* for ``player``: empty squares with no own
    edge-neighbour and at least one own corner-neighbour."""
    own = player + 1
    total = 0
    for y in range(size):
        row = board[y]
        for x in range(size):
            if row[x] != 0:
                continue
            if x > 0 and row[x - 1] == own:
                continue
            if x + 1 < size and row[x + 1] == own:
                continue
            if y > 0 and board[y - 1][x] == own:
                continue
            if y + 1 < size and board[y + 1][x] == own:
                continue
            if ((x > 0 and y > 0 and board[y - 1][x - 1] == own)
                    or (x + 1 < size and y > 0 and board[y - 1][x + 1] == own)
                    or (x > 0 and y + 1 < size and board[y + 1][x - 1] == own)
                    or (x + 1 < size and y + 1 < size
                        and board[y + 1][x + 1] == own)):
                total += 1
    return total


class MobilityGreedyBot:
    name = "mobility"

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def choose(self, env: Any, player: int,
               legal: List[Tuple]) -> Optional[Tuple]:
        if not legal:
            return None
        opp = 1 - player
        own = player + 1
        board, size = env.board, env.size
        max_size = max(len(m[4]) for m in legal)
        ex, ey = env.start_squares[opp]

        best, best_score = None, float("-inf")
        for move in legal:
            cells = move[4]
            if len(cells) != max_size:        # always spend the biggest piece
                continue
            # Place the piece, read both anchor counts, take it back.
            for cx, cy in cells:
                board[cy][cx] = own
            my_anchors = _anchor_count(board, size, player)
            opp_anchors = _anchor_count(board, size, opp)
            for cx, cy in cells:
                board[cy][cx] = 0

            n = len(cells)
            center = sum(max(abs(cx - _CENTER), abs(cy - _CENTER))
                         for cx, cy in cells) / n
            enemy = sum(abs(cx - ex) + abs(cy - ey) for cx, cy in cells) / n
            score = (_W_OWN * my_anchors - _W_OPP * opp_anchors
                     - _W_CENTER * center - _W_ENEMY * enemy
                     + self.rng.random() * _JITTER)
            if score > best_score:
                best_score, best = score, move
        return best
