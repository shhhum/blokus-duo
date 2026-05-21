"""Head-to-head comparison of the three trained checkpoints.

- Phase A: tiny REINFORCE PolicyNet (`agent_reinforce.PolicyNet`), `PolicyBot`
  at temperature 0.
- Phase B: `PolicyValueNet` trained with PPO, `PVBot` at temperature 0.
- Phase C: `PolicyValueNet` trained with AZ, evaluated with MCTS at inference.

Reports win/loss/draw between each pair (2 sides x N games each) and Elo.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Tuple

import torch

from blokus.agents.greedy_bot import GreedyLargestBot
from blokus.agents.policy_bot import PolicyBot
from blokus.agents.pv_bot import PVBot
from blokus.agents.random_bot import RandomBot
from blokus.search.mcts import MCTS
from blokus.evaluation.benchmarks import evaluate
from blokus.evaluation.elo import elo_summary, tournament_elo


def load_phase_a(path: str):
    from blokus.nn.agent_reinforce import PolicyNet
    net = PolicyNet()
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt["policy_state"] if isinstance(ckpt, dict) and "policy_state" in ckpt else ckpt
    net.load_state_dict(state)
    net.eval()
    return net


def load_phase_pv(path: str, n_blocks: int, channels: int):
    from blokus.nn.nets import NetConfig, PolicyValueNet
    net = PolicyValueNet(NetConfig(n_blocks=n_blocks, channels=channels))
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt["policy_state"] if isinstance(ckpt, dict) and "policy_state" in ckpt else ckpt
    net.load_state_dict(state)
    net.eval()
    return net


class MCTSBot:
    name = "mcts"

    def __init__(self, mcts: MCTS, temperature: float = 0.0) -> None:
        self.mcts = mcts
        self.temperature = temperature

    def choose(self, env, player, legal):
        import numpy as np
        if not legal:
            return None
        root = self.mcts.run(env, player)
        if root.N is None or len(root.N) == 0:
            return None
        if self.temperature <= 1e-6:
            idx = int(np.argmax(root.N))
        else:
            counts = root.N.astype("float64") ** (1.0 / self.temperature)
            probs = counts / counts.sum()
            idx = int(np.random.choice(len(probs), p=probs))
        return root.legal_moves[idx]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase-a", required=True, help="Path to Phase A policy_final.pt")
    ap.add_argument("--phase-b", required=True, help="Path to Phase B policy_final.pt")
    ap.add_argument("--phase-c", required=True, help="Path to Phase C policy_final.pt")
    ap.add_argument("--phase-b-blocks", type=int, default=5)
    ap.add_argument("--phase-b-channels", type=int, default=64)
    ap.add_argument("--phase-c-blocks", type=int, default=6)
    ap.add_argument("--phase-c-channels", type=int, default=64)
    ap.add_argument("--c-sims", type=int, default=64)
    ap.add_argument("--n-games", type=int, default=8)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    print(f"Loading Phase A from {args.phase_a}")
    net_a = load_phase_a(args.phase_a)
    print(f"Loading Phase B from {args.phase_b}")
    net_b = load_phase_pv(args.phase_b, args.phase_b_blocks, args.phase_b_channels)
    print(f"Loading Phase C from {args.phase_c}")
    net_c = load_phase_pv(args.phase_c, args.phase_c_blocks, args.phase_c_channels)

    bot_a = PolicyBot(net_a, device=args.device, temperature=0.0)
    bot_b = PVBot(net_b, device=args.device, temperature=0.0)
    mcts_c = MCTS(net_c, device=args.device, sims=args.c_sims, add_dirichlet_at_root=False)
    bot_c_mcts = MCTSBot(mcts_c, temperature=0.0)
    bot_c_raw = PVBot(net_c, device=args.device, temperature=0.0)

    fixed = {
        "random": RandomBot(seed=0),
        "greedy": GreedyLargestBot(seed=0),
    }

    print("\n=== vs fixed opponents (15 games each, alternating starts) ===")
    for nm_bot, bot in [("phaseA", bot_a), ("phaseB", bot_b), ("phaseC_raw", bot_c_raw), ("phaseC_mcts", bot_c_mcts)]:
        for nm_opp, opp in fixed.items():
            r = evaluate(bot, opp, n_games=args.n_games)
            print(
                f"  {nm_bot:>12s} vs {nm_opp:>6s}: "
                f"win={r.win_rate:.2f} (W/D/L {r.wins}/{r.draws}/{r.losses}) "
                f"diff={r.mean_score_diff:+.1f} score_self={r.mean_score_self:.1f}"
            )

    print("\n=== head-to-head ===")
    pairs = [("phaseA", bot_a, "phaseB", bot_b),
             ("phaseA", bot_a, "phaseC_mcts", bot_c_mcts),
             ("phaseB", bot_b, "phaseC_mcts", bot_c_mcts)]
    for nm1, b1, nm2, b2 in pairs:
        r = evaluate(b1, b2, n_games=args.n_games)
        print(
            f"  {nm1:>12s} vs {nm2:>12s}: "
            f"{nm1} win={r.win_rate:.2f} (W/D/L {r.wins}/{r.draws}/{r.losses}) "
            f"diff={r.mean_score_diff:+.1f}"
        )

    print("\n=== tournament Elo (round-robin, 2 games per pair) ===")
    table = tournament_elo(
        [("phaseA", bot_a), ("phaseB", bot_b), ("phaseC_mcts", bot_c_mcts),
         ("random", fixed["random"]), ("greedy", fixed["greedy"])],
        n_games_per_pair=2,
    )
    print(elo_summary(table))


if __name__ == "__main__":
    main()
