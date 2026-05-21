"""Fixed-opponent benchmarks for tracking RL progress.

Always plays N games at *each* starting position (so home-field advantage
doesn't bias results). Returns aggregate win/draw/loss, mean score diff, and
mean total score.

Usage:
    from blokus.evaluation.benchmarks import evaluate
    from blokus.agents.random_bot import RandomBot
    res = evaluate(my_bot, RandomBot(), n_games=20)
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional

from blokus.core.env_fast import BlokusDuoEnvFast as BlokusDuoEnv


@dataclass
class EvalResult:
    wins: int
    draws: int
    losses: int
    mean_score_diff: float
    mean_score_self: float
    mean_score_opp: float
    n_games: int

    @property
    def win_rate(self) -> float:
        return self.wins / max(1, self.n_games)

    @property
    def non_loss_rate(self) -> float:
        return (self.wins + self.draws) / max(1, self.n_games)

    def as_dict(self, prefix: str = "") -> Dict[str, float]:
        return {
            f"{prefix}win_rate": self.win_rate,
            f"{prefix}non_loss_rate": self.non_loss_rate,
            f"{prefix}mean_score_diff": self.mean_score_diff,
            f"{prefix}mean_score_self": self.mean_score_self,
            f"{prefix}mean_score_opp": self.mean_score_opp,
        }


def _play_game(bot_self, bot_opp, self_starts: bool, seed: int) -> Dict[str, int]:
    env = BlokusDuoEnv(seed=seed)
    env.reset(seed=seed)
    self_player = 0 if self_starts else 1
    opp_player = 1 - self_player
    bots = {self_player: bot_self, opp_player: bot_opp}

    while not env.is_terminal():
        legal = env.legal_moves(env.turn)
        bot = bots[env.turn]
        move = bot.choose(env, env.turn, legal)
        env.step(move)

    s_self = env.scores[self_player]
    s_opp = env.scores[opp_player]
    return {"self": s_self, "opp": s_opp, "diff": s_self - s_opp}


def evaluate(bot_self: Any, bot_opp: Any, n_games: int = 20, base_seed: int = 1_000_000) -> EvalResult:
    """Play `n_games` total, half with `bot_self` going first."""
    wins = draws = losses = 0
    diffs = []
    self_scores = []
    opp_scores = []
    for i in range(n_games):
        starts = (i % 2 == 0)
        out = _play_game(bot_self, bot_opp, self_starts=starts, seed=base_seed + i)
        diffs.append(out["diff"])
        self_scores.append(out["self"])
        opp_scores.append(out["opp"])
        if out["diff"] > 0:
            wins += 1
        elif out["diff"] < 0:
            losses += 1
        else:
            draws += 1
    return EvalResult(
        wins=wins,
        draws=draws,
        losses=losses,
        mean_score_diff=sum(diffs) / n_games,
        mean_score_self=sum(self_scores) / n_games,
        mean_score_opp=sum(opp_scores) / n_games,
        n_games=n_games,
    )
