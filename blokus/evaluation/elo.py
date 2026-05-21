"""Lightweight Elo / round-robin tournament helpers.

Used by `train_az.py` to estimate the latest model's strength relative to the
opponent pool. We treat each `(bot_a vs bot_b)` game as an Elo update with
K=32; the player who scores the bigger total wins (draws score 0.5).

The dictionary returned by `tournament_elo` looks like
`{name: {"rating": float, "n_games": int, "wins": int, "draws": int, "losses": int}}`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Tuple

from blokus.evaluation.benchmarks import _play_game


@dataclass
class EloEntry:
    rating: float = 1500.0
    n_games: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0


def _expected(a: float, b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((b - a) / 400.0))


def update_elo(r_a: float, r_b: float, score_a: float, k: float = 32.0) -> Tuple[float, float]:
    ea = _expected(r_a, r_b)
    eb = 1.0 - ea
    sa = score_a
    sb = 1.0 - sa
    return r_a + k * (sa - ea), r_b + k * (sb - eb)


def tournament_elo(
    named_bots: Iterable[Tuple[str, object]],
    n_games_per_pair: int = 4,
    k: float = 32.0,
    base_seed: int = 9_000_001,
) -> Dict[str, EloEntry]:
    """Round-robin among the given bots. Returns Elo table."""
    bots = list(named_bots)
    entries: Dict[str, EloEntry] = {name: EloEntry() for name, _ in bots}
    if len(bots) < 2:
        return entries
    rng_seed = base_seed
    for i in range(len(bots)):
        for j in range(len(bots)):
            if i == j:
                continue
            name_a, bot_a = bots[i]
            name_b, bot_b = bots[j]
            for g in range(n_games_per_pair):
                rng_seed += 1
                result = _play_game(bot_a, bot_b, self_starts=(g % 2 == 0), seed=rng_seed)
                d = result["diff"]
                if d > 0:
                    sa = 1.0; entries[name_a].wins += 1; entries[name_b].losses += 1
                elif d < 0:
                    sa = 0.0; entries[name_a].losses += 1; entries[name_b].wins += 1
                else:
                    sa = 0.5; entries[name_a].draws += 1; entries[name_b].draws += 1
                new_a, new_b = update_elo(entries[name_a].rating, entries[name_b].rating, sa, k)
                entries[name_a].rating = new_a
                entries[name_b].rating = new_b
                entries[name_a].n_games += 1
                entries[name_b].n_games += 1
    return entries


def elo_summary(table: Dict[str, EloEntry]) -> str:
    rows = sorted(table.items(), key=lambda kv: -kv[1].rating)
    out = []
    for name, e in rows:
        out.append(f"  {name:>14s}  Elo {e.rating:7.1f}  n={e.n_games:3d}  W/D/L={e.wins:3d}/{e.draws:3d}/{e.losses:3d}")
    return "\n".join(out)
