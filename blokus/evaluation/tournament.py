"""Round-robin tournament — the head-to-head skill matrix.

Plays every catalogued opponent against every other and reports:

* a **win-rate matrix** — each row's score against each column,
* an **overall ranking** by win rate (draws count as a half), plus Elo, and
* a **monotonicity check** — does every bot beat everyone ranked below it?

A strictly triangular matrix is the proof that the difficulty ladder is real.

    python -m blokus.evaluation.tournament              # full matrix
    python -m blokus.evaluation.tournament --games 3    # 3 games/colour/pair
    python -m blokus.evaluation.tournament --probe      # time the bots, ETA only

Run with the server venv (torch + numpy):

    .venv-server/bin/python -u -m blokus.evaluation.tournament
"""

from __future__ import annotations

import argparse
import time
from typing import List, Tuple

from blokus.core.env_fast import BlokusDuoEnvFast
from blokus.evaluation.benchmarks import _play_game
from blokus.evaluation.elo import update_elo

Bot = Tuple[str, object, int]  # (short name, bot, catalog tier)


# --------------------------------------------------------------------------- #
#  Bot loading
# --------------------------------------------------------------------------- #
class MCTSBot:
    """Wraps an AlphaZero net so MCTS inference fits the choose() interface."""

    def __init__(self, net, sims: int = 48, device: str = "cpu") -> None:
        self.net = net
        self.sims = sims
        self.device = device

    def choose(self, env, player, legal):
        if not legal:
            return None
        import numpy as np

        from blokus.search.mcts import MCTS

        mcts = MCTS(self.net, device=self.device, sims=self.sims,
                    add_dirichlet_at_root=False)
        root = mcts.run(env, player)
        if root.N is None or len(root.N) == 0:
            return legal[0]
        return root.legal_moves[int(np.argmax(root.N))]


_SHORT = {"random": "Random", "greedy": "Greedy", "mobility": "Mobility",
          "phaseA": "REINFORCE", "phaseB": "PPO", "phaseC_mcts": "AlphaZero"}


def load_bots(sims: int) -> List[Bot]:
    """Build every catalogued opponent as a (name, bot, tier) triple."""
    from blokus.server.serve import _REGISTRY, _build_bot

    bots: List[Bot] = []
    for entry in _REGISTRY.values():
        loaded = _build_bot(entry)
        if loaded[0] in ("bot", "pv"):
            bot = loaded[1]
        elif loaded[0] == "mcts":
            bot = MCTSBot(loaded[1], sims=sims)
        else:
            continue
        name = _SHORT.get(entry["kind"], entry["label"])
        bots.append((name, bot, entry["tier"]))
    return bots


# --------------------------------------------------------------------------- #
#  Round-robin
# --------------------------------------------------------------------------- #
def run_tournament(bots: List[Bot], games: int):
    """Play the full round-robin. Returns (wins, draws, game_log)."""
    n = len(bots)
    wins = [[0] * n for _ in range(n)]    # wins[i][j] = games i beat j
    draws = [[0] * n for _ in range(n)]
    log: List[Tuple[int, int, float]] = []   # (i, j, score_i) for Elo
    seed = 5_000_000
    t0 = time.time()
    pair_no = 0
    total_pairs = n * (n - 1) // 2
    for i in range(n):
        for j in range(i + 1, n):
            pair_no += 1
            for _g in range(games):
                for starts_i in (True, False):
                    seed += 1
                    out = _play_game(bots[i][1], bots[j][1], starts_i, seed)
                    d = out["diff"]
                    if d > 0:
                        wins[i][j] += 1
                        log.append((i, j, 1.0))
                    elif d < 0:
                        wins[j][i] += 1
                        log.append((i, j, 0.0))
                    else:
                        draws[i][j] += 1
                        draws[j][i] += 1
                        log.append((i, j, 0.5))
            print("  [%2d/%2d] %-12s vs %-12s   %.0fs elapsed"
                  % (pair_no, total_pairs, bots[i][0], bots[j][0],
                     time.time() - t0), flush=True)
    return wins, draws, log


def _win_rates(wins, draws, n):
    """wr[i][j] = i's score vs j (draws count as half), or None on the diagonal."""
    wr = [[None] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            total = wins[i][j] + wins[j][i] + draws[i][j]
            wr[i][j] = (wins[i][j] + 0.5 * draws[i][j]) / total if total else 0.0
    return wr


def _elo(log, n):
    """One-pass Elo over the game log (K=32), same convention as elo.py."""
    rating = [1500.0] * n
    for (i, j, score_i) in log:
        rating[i], rating[j] = update_elo(rating[i], rating[j], score_i)
    return rating


# --------------------------------------------------------------------------- #
#  Reporting
# --------------------------------------------------------------------------- #
def report(bots: List[Bot], wins, draws, log) -> None:
    n = len(bots)
    wr = _win_rates(wins, draws, n)
    elo = _elo(log, n)
    # overall score% — total points / total games, draws as half
    score = []
    for i in range(n):
        pts = sum(wins[i][j] + 0.5 * draws[i][j] for j in range(n) if j != i)
        gms = sum(wins[i][j] + wins[j][i] + draws[i][j]
                  for j in range(n) if j != i)
        score.append(pts / gms if gms else 0.0)
    order = sorted(range(n), key=lambda k: (-score[k], -elo[k]))

    print("\n" + "=" * 64)
    print("HEAD-TO-HEAD WIN-RATE MATRIX  (row's score vs column, %)")
    print("=" * 64)
    print(" " * 12 + "".join("%8s" % bots[k][0][:7] for k in order))
    for ri in order:
        cells = ""
        for cj in order:
            if ri == cj:
                cells += "%8s" % "·"
            else:
                cells += "%7d%%" % round(wr[ri][cj] * 100)
        print("%-12s%s" % (bots[ri][0], cells))

    print("\n" + "=" * 64)
    print("RANKING")
    print("=" * 64)
    print("  %-12s %6s  %6s  %5s   %s" %
          ("bot", "score", "Elo", "tier", "record (W-D-L)"))
    for rank, k in enumerate(order, 1):
        w = sum(wins[k][j] for j in range(n) if j != k)
        d = sum(draws[k][j] for j in range(n) if j != k)
        losses = sum(wins[j][k] for j in range(n) if j != k)
        print("  %d. %-9s %5.0f%%  %6.0f  %5d   %d-%d-%d" %
              (rank, bots[k][0], score[k] * 100, elo[k], bots[k][2],
               w, d, losses))

    # monotonicity — a higher-ranked bot scoring < 50% vs a lower-ranked one.
    # Adjacent inversions are statistical ties; a 2+ rank-gap one is a real
    # ordering problem.
    inversions = []
    for a in range(n):
        for b in range(a + 1, n):
            i, j = order[a], order[b]
            if wr[i][j] < 0.5:
                inversions.append((a + 1, bots[i][0], b + 1, bots[j][0],
                                   wr[i][j], b - a))
    big = [v for v in inversions if v[5] >= 2]
    print("\n" + "=" * 64)
    print("MONOTONICITY")
    if not inversions:
        print("  ✓ strict — every bot beat everyone ranked below it.")
    else:
        adj = len(inversions) - len(big)
        print("  %d inversion(s): %d adjacent (statistical ties), %d across a"
              " 2+ rank gap." % (len(inversions), adj, len(big)))
        for ra, hi, rb, lo, rate, gap in inversions:
            tag = "   <-- real" if gap >= 2 else ""
            print("    #%d %s scored %.0f%% vs #%d %s%s"
                  % (ra, hi, rate * 100, rb, lo, tag))
    if not big:
        print("  => ladder holds: no bot is beaten by anything materially weaker.")
    else:
        print("  => %d genuine ordering problem(s) flagged above." % len(big))
    print("=" * 64)


def probe(bots: List[Bot], games: int) -> None:
    """Time each bot and estimate the full-tournament runtime."""
    print("Timing each bot (avg per move over a short game) ...\n")
    per_move = {}
    for name, bot, _tier in bots:
        env = BlokusDuoEnvFast(seed=3)
        env.reset(seed=3)
        times = []
        for _ in range(8):
            if env.is_terminal():
                break
            p = env.turn
            legal = env.legal_moves(p)
            t0 = time.time()
            mv = bot.choose(env, p, legal) if p == 0 else (legal[0] if legal else None)
            if p == 0:
                times.append(time.time() - t0)
            env.step(mv)
        per_move[name] = sum(times) / max(1, len(times))
        print("  %-12s %.3f s/move" % (name, per_move[name]))
    n = len(bots)
    moves_per_bot = (n - 1) * games * 2 * 16   # ~16 moves/game
    total = sum(per_move[nm] * moves_per_bot for nm, _, _ in bots)
    print("\nEstimated full tournament (--games %d): ~%.0f min"
          % (games, total / 60.0))


def main() -> None:
    ap = argparse.ArgumentParser(description="Blokus Duo skill-matrix tournament")
    ap.add_argument("--games", type=int, default=2,
                    help="games per colour per pair (total per matchup = 2x)")
    ap.add_argument("--sims", type=int, default=48,
                    help="MCTS simulations for the AlphaZero bot")
    ap.add_argument("--probe", action="store_true",
                    help="only time the bots and print an ETA")
    args = ap.parse_args()

    print("Loading opponents ...")
    bots = load_bots(sims=args.sims)
    print("  %d opponents: %s\n" % (len(bots), ", ".join(b[0] for b in bots)))

    if args.probe:
        probe(bots, args.games)
        return

    print("Round-robin: %d pairs x %d games/colour ...\n"
          % (len(bots) * (len(bots) - 1) // 2, args.games))
    wins, draws, log = run_tournament(bots, args.games)
    report(bots, wins, draws, log)


if __name__ == "__main__":
    main()
