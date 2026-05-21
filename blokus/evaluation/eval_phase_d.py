"""Phase D verification — does the alpha-beta difficulty ladder hold up?

    python -m blokus.evaluation.eval_phase_d smoke   # one game + move timing
    python -m blokus.evaluation.eval_phase_d ladder  # Elo + Grandmaster checks
    python -m blokus.evaluation.eval_phase_d full    # full benchmark suite

Run with the server venv so numpy is available:

    .venv-server/bin/python -u -m blokus.evaluation.eval_phase_d smoke
"""

import sys
import time

from blokus.agents.alphabeta_bot import AlphaBetaBot
from blokus.agents.greedy_bot import GreedyLargestBot
from blokus.agents.random_bot import RandomBot
from blokus.evaluation.benchmarks import evaluate
from blokus.evaluation.elo import elo_summary, tournament_elo
from blokus.core.env_fast import BlokusDuoEnvFast


def _timed_game(bot0, bot1, seed=12345):
    env = BlokusDuoEnvFast(seed=seed)
    env.reset(seed=seed)
    bots = {0: bot0, 1: bot1}
    move_times = {0: [], 1: []}
    while not env.is_terminal():
        p = env.turn
        legal = env.legal_moves(p)
        t0 = time.time()
        mv = bots[p].choose(env, p, legal)
        move_times[p].append(time.time() - t0)
        env.step(mv)
    return env.scores, move_times


def smoke():
    print("== Phase D smoke test ==\n")
    for preset in ("apprentice", "strategist", "grandmaster"):
        AlphaBetaBot.from_preset(preset)
        print("  preset %-12s instantiated OK" % preset)

    print("\nOne full game: Strategist (p0) vs Random (p1) ...")
    scores, mt = _timed_game(AlphaBetaBot.from_preset("strategist"),
                             RandomBot(seed=1))
    avg = sum(mt[0]) / max(1, len(mt[0]))
    verdict = "WIN" if scores[0] > scores[1] else (
        "DRAW" if scores[0] == scores[1] else "LOSS")
    print("  result: p0=%d  p1=%d  -> Strategist %s" % (
        scores[0], scores[1], verdict))
    print("  Strategist: %d moves, avg %.2fs/move" % (len(mt[0]), avg))

    print("\nMove-time probe (8 plies vs greedy, bot as p0):")
    for preset in ("apprentice", "strategist", "grandmaster"):
        bot = AlphaBetaBot.from_preset(preset)
        opp = GreedyLargestBot(seed=2)
        env = BlokusDuoEnvFast(seed=7)
        env.reset(seed=7)
        times = []
        for _ in range(8):
            if env.is_terminal():
                break
            p = env.turn
            legal = env.legal_moves(p)
            t0 = time.time()
            mv = (bot if p == 0 else opp).choose(env, p, legal)
            if p == 0:
                times.append(time.time() - t0)
            env.step(mv)
        print("  %-12s avg %.2fs/move (%d moves)" % (
            preset, sum(times) / max(1, len(times)), len(times)))
    print("\nsmoke OK")


def full():
    print("== Phase D full evaluation ==\n")
    rnd = RandomBot(seed=1)
    greedy = GreedyLargestBot(seed=1)
    apprentice = AlphaBetaBot.from_preset("apprentice", seed=1)
    strategist = AlphaBetaBot.from_preset("strategist", seed=1)

    print("benchmarks (alternating start):")
    for name, a, b, n in [
        ("Strategist vs Greedy", strategist, greedy, 8),
        ("Strategist vs Random", strategist, rnd, 4),
        ("Apprentice vs Greedy", apprentice, greedy, 8),
        ("Apprentice vs Random", apprentice, rnd, 6),
    ]:
        t0 = time.time()
        res = evaluate(a, b, n_games=n)
        print("  %-22s win=%.2f  score_diff=%+.1f  W/D/L=%d/%d/%d  (%.0fs)" % (
            name, res.win_rate, res.mean_score_diff,
            res.wins, res.draws, res.losses, time.time() - t0))

    print("\nround-robin Elo (Random / Greedy / Apprentice / Strategist):")
    t0 = time.time()
    table = tournament_elo(
        [("Random", rnd), ("Greedy", greedy),
         ("Apprentice", apprentice), ("Strategist", strategist)],
        n_games_per_pair=2,
    )
    print(elo_summary(table))
    print("  (%.0fs)" % (time.time() - t0))

    print("\nGrandmaster spot-check vs Strategist (2 games):")
    res = evaluate(AlphaBetaBot.from_preset("grandmaster", seed=1),
                   strategist, n_games=2)
    print("  Grandmaster vs Strategist  win=%.2f  score_diff=%+.1f" % (
        res.win_rate, res.mean_score_diff))
    print("\nfull evaluation done")


def ladder():
    print("== Phase D ladder check ==\n")
    rnd = RandomBot(seed=1)
    greedy = GreedyLargestBot(seed=1)
    apprentice = AlphaBetaBot.from_preset("apprentice", seed=1)
    strategist = AlphaBetaBot.from_preset("strategist", seed=1)
    grandmaster = AlphaBetaBot.from_preset("grandmaster", seed=1)

    print("round-robin Elo (Random / Greedy / Apprentice / Strategist):")
    t0 = time.time()
    table = tournament_elo(
        [("Random", rnd), ("Greedy", greedy),
         ("Apprentice", apprentice), ("Strategist", strategist)],
        n_games_per_pair=2,
    )
    print(elo_summary(table))
    print("  (%.0fs)\n" % (time.time() - t0))

    print("Grandmaster head-to-head:")
    for name, opp, n in [("vs Strategist", strategist, 4),
                         ("vs Greedy", greedy, 4)]:
        res = evaluate(grandmaster, opp, n_games=n)
        print("  Grandmaster %-14s win=%.2f  score_diff=%+.1f  W/D/L=%d/%d/%d" % (
            name, res.win_rate, res.mean_score_diff,
            res.wins, res.draws, res.losses))
    print("\nladder check done")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    {"smoke": smoke, "full": full, "ladder": ladder}.get(mode, smoke)()
