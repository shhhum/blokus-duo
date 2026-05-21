"""Phase B training loop: PPO + spatial PolicyValueNet + opponent pool.

Workflow per iteration:
1. Collect `--rollout-eps` self-play episodes against a mixture opponent:
   * `pool_self_prob` against the current network (mirror self-play)
   * `pool_snapshot_prob` against a random older snapshot
   * `pool_greedy_prob` against `GreedyLargestBot`
2. Compute GAE advantages on the learner's *own* steps from every episode
   (when playing against a non-learner opponent, only the learner-side steps
   produce training samples).
3. Run `n_epochs` PPO updates with clipped objective + value loss + entropy.
4. Every `--snapshot-every` iterations, drop a snapshot into the pool and
   evict the oldest if at capacity.
5. Every `--bench-every` iterations, evaluate vs RandomBot and GreedyLargestBot.

A small early-game shaped bonus is added: +η for each piece of size >=4 placed
in the first 8 moves of the player. η is annealed from `--shape-start` to 0.0
over the first half of training, then disabled.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from collections import Counter, deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from blokus.agents.greedy_bot import GreedyLargestBot
from blokus.agents.pv_bot import PVBot
from blokus.agents.random_bot import RandomBot
from blokus.training.ppo import PPOTrainer, RolloutStep, Trajectory
from blokus.evaluation.benchmarks import evaluate
from blokus.core.encoding import moves_to_tensors, state_to_planes
from blokus.core.env_fast import BlokusDuoEnvFast as BlokusDuoEnv
from blokus.evaluation.metrics import MetricsLogger, mode_collapse_score
from blokus.nn.nets import NetConfig, PolicyValueNet


PIECE_SIZES = [1, 2, 3, 3, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5]


def pick_device(name: str) -> str:
    if name and name.lower() != "auto":
        return name.lower()
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _shape_bonus(piece_id: int, move_idx_in_player: int, eta: float) -> float:
    """Light curriculum bonus to nudge early-game big-piece play."""
    if eta <= 0.0 or move_idx_in_player >= 8:
        return 0.0
    sz = PIECE_SIZES[piece_id]
    if sz >= 5:
        return eta
    if sz >= 4:
        return 0.5 * eta
    return 0.0


# ----------------------------- opponent pool ----------------------------- #
class OpponentPool:
    def __init__(self, capacity: int = 16, device: str = "cpu") -> None:
        self.capacity = capacity
        self.device = device
        self.snapshots: List[Dict] = []

    def add(self, state_dict: Dict) -> None:
        # Move to CPU for storage to keep MPS memory lean.
        cpu_state = {k: v.detach().to("cpu").clone() for k, v in state_dict.items()}
        self.snapshots.append(cpu_state)
        if len(self.snapshots) > self.capacity:
            self.snapshots.pop(0)

    def sample_bot(self, net_template: PolicyValueNet, rng: random.Random) -> Optional[PVBot]:
        if not self.snapshots:
            return None
        state = rng.choice(self.snapshots)
        net_copy = copy.deepcopy(net_template).to(self.device)
        net_copy.load_state_dict({k: v.to(self.device) for k, v in state.items()})
        net_copy.eval()
        return PVBot(net_copy, device=self.device, temperature=0.7)


# ----------------------------- rollout loop ----------------------------- #
def play_episode(
    trainer: PPOTrainer,
    env: BlokusDuoEnv,
    seed: int,
    learner_player: Optional[int],
    opponent: Optional[Any],
    shape_eta: float,
) -> Tuple[List[Trajectory], Dict[str, Any]]:
    """Play one episode. Returns trajectories *only for the learner's side*.

    If `opponent` is None, both sides are the learner (mirror self-play) and
    both produce trajectories. If `opponent` is provided, only the learner
    player produces a trajectory; the other side plays via `opponent.choose`.
    """
    env.reset(seed=seed)
    trajs = {0: Trajectory(), 1: Trajectory()}
    move_idx_per_player = [0, 0]
    last_first_move = None

    while not env.is_terminal():
        cur = env.turn
        legal = env.legal_moves(cur)
        is_learner = (opponent is None) or (cur == learner_player)

        if not legal:
            env.step(None)
            continue

        if is_learner:
            planes = state_to_planes(env, cur)
            piece_ids, orient_ids, cell_flat, cell_count = moves_to_tensors(env, legal)
            action_idx, logp, value, _probs = trainer.act(
                planes, piece_ids, orient_ids, cell_flat, cell_count, deterministic=False
            )
            move = legal[action_idx]
            # Shaped (intermediate) reward: small bonus for big pieces early.
            r_shape = _shape_bonus(move[0], move_idx_per_player[cur], shape_eta)
            step = RolloutStep(
                planes=planes,
                piece_ids=piece_ids,
                orient_ids=orient_ids,
                cell_flat=cell_flat,
                cell_count=cell_count,
                action_idx=action_idx,
                logp=logp,
                value=value,
                reward=r_shape,
                player=cur,
            )
            trajs[cur].steps.append(step)
        else:
            move = opponent.choose(env, cur, legal)

        if env.step_count == 0:
            a = move
            last_first_move = (a[0], a[1], a[2], a[3]) if a is not None else ("pass",)
        move_idx_per_player[cur] += 1
        env.step(move)

    # Terminal reward (sign of score diff) added to the last step of each side
    # we actually trained on.
    s0, s1 = env.scores
    z0 = 1.0 if s0 > s1 else (-1.0 if s0 < s1 else 0.0)
    z1 = -z0
    if trajs[0].steps:
        trajs[0].steps[-1].reward += z0
    if trajs[1].steps:
        trajs[1].steps[-1].reward += z1

    meta = {
        "scores": env.scores[:],
        "first_move": last_first_move,
        "first5_p0": _first5_piece_size(env, player=0),
        "first5_p1": _first5_piece_size(env, player=1),
    }

    out: List[Trajectory] = []
    if opponent is None:
        out.append(trajs[0])
        out.append(trajs[1])
    else:
        out.append(trajs[learner_player])
    return out, meta


def _first5_piece_size(env, player: int) -> float:
    pids: List[int] = []
    for s in env.move_history:
        if s["player"] != player:
            continue
        if s["action"] == "pass":
            continue
        pids.append(s["action"]["piece_id"])
        if len(pids) == 5:
            break
    if not pids:
        return 0.0
    return sum(PIECE_SIZES[p] for p in pids) / len(pids)


# --------------------------------- main --------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=200)
    ap.add_argument("--rollout-eps", type=int, default=16)
    ap.add_argument("--out", type=str, default="runs_ppo")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef-start", type=float, default=0.02)
    ap.add_argument("--ent-coef-end", type=float, default=0.005)
    ap.add_argument("--n-epochs", type=int, default=4)
    ap.add_argument("--minibatch-size", type=int, default=64)
    ap.add_argument("--n-blocks", type=int, default=5)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--pool-self-prob", type=float, default=0.7)
    ap.add_argument("--pool-snapshot-prob", type=float, default=0.2)
    ap.add_argument("--pool-greedy-prob", type=float, default=0.1)
    ap.add_argument("--snapshot-every", type=int, default=20)
    ap.add_argument("--pool-capacity", type=int, default=16)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--bench-every", type=int, default=10)
    ap.add_argument("--bench-games", type=int, default=20)
    ap.add_argument("--shape-start", type=float, default=0.2)
    ap.add_argument("--resume", type=str, default="")
    args = ap.parse_args()

    device = pick_device(args.device)
    print(f"PPO training on device: {device}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    run_dir = os.path.join(args.out, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    models_dir = os.path.join(run_dir, "models")
    pool_dir = os.path.join(run_dir, "pool")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(pool_dir, exist_ok=True)
    logger = MetricsLogger(run_dir)
    with open(os.path.join(run_dir, "args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    cfg = NetConfig(n_blocks=args.n_blocks, channels=args.channels)
    net = PolicyValueNet(cfg)
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        state = ckpt["policy_state"] if isinstance(ckpt, dict) and "policy_state" in ckpt else ckpt
        net.load_state_dict(state)
        print(f"Resumed from {args.resume}")
    trainer = PPOTrainer(
        net,
        device=device,
        lr=args.lr,
        gamma=args.gamma,
        lam=args.lam,
        clip_eps=args.clip_eps,
        vf_coef=args.vf_coef,
        ent_coef=args.ent_coef_start,
        n_epochs=args.n_epochs,
        minibatch_size=args.minibatch_size,
    )

    pool = OpponentPool(capacity=args.pool_capacity, device=device)
    pool_rng = random.Random(args.seed + 91)

    first_moves_window: deque = deque(maxlen=80)
    first5_window: deque = deque(maxlen=80)
    score_window: deque = deque(maxlen=80)

    for it in range(1, args.iterations + 1):
        progress = (it - 1) / max(1, args.iterations)
        ent_coef = args.ent_coef_start + progress * (args.ent_coef_end - args.ent_coef_start)
        trainer.ent_coef = ent_coef
        shape_eta = max(0.0, args.shape_start * (1.0 - 2.0 * progress))  # zero after halfway

        # Collect rollouts.
        all_trajectories: List[Trajectory] = []
        n_games = 0
        for k in range(args.rollout_eps):
            # Sample opponent.
            r = random.random()
            if r < args.pool_self_prob or not pool.snapshots:
                # Mirror self-play.
                env = BlokusDuoEnv(seed=args.seed + it * 1000 + k)
                trajs, meta = play_episode(trainer, env, args.seed + it * 1000 + k,
                                            learner_player=None, opponent=None,
                                            shape_eta=shape_eta)
            elif r < args.pool_self_prob + args.pool_snapshot_prob:
                env = BlokusDuoEnv(seed=args.seed + it * 1000 + k)
                opp_bot = pool.sample_bot(net, pool_rng)
                if opp_bot is None:
                    trajs, meta = play_episode(trainer, env, args.seed + it * 1000 + k,
                                                learner_player=None, opponent=None,
                                                shape_eta=shape_eta)
                else:
                    learner_player = k % 2
                    trajs, meta = play_episode(trainer, env, args.seed + it * 1000 + k,
                                                learner_player=learner_player, opponent=opp_bot,
                                                shape_eta=shape_eta)
            else:
                env = BlokusDuoEnv(seed=args.seed + it * 1000 + k)
                opp_bot = GreedyLargestBot(seed=args.seed + it + k)
                learner_player = k % 2
                trajs, meta = play_episode(trainer, env, args.seed + it * 1000 + k,
                                            learner_player=learner_player, opponent=opp_bot,
                                            shape_eta=shape_eta)
            all_trajectories.extend(trajs)
            n_games += 1
            first_moves_window.append(meta["first_move"])
            score_window.append(meta["scores"][0] - meta["scores"][1])
            first5_window.append(meta["first5_p0"])

        # Build flat batch and update.
        flat = trainer.finalise_trajectories(all_trajectories)
        update_stats = trainer.update(flat)

        # Logging.
        mc = mode_collapse_score(first_moves_window)
        log_row = {
            "iteration": it,
            "n_games": n_games,
            "n_trajectories": sum(1 for t in all_trajectories if t.steps),
            "ent_coef": ent_coef,
            "shape_eta": shape_eta,
            "window/mode_collapse": mc,
            "window/mean_score_diff": (sum(score_window) / len(score_window)) if score_window else 0.0,
            "window/mean_first5_size": (sum(first5_window) / len(first5_window)) if first5_window else 0.0,
            **update_stats,
        }
        logger.log(**log_row)
        print(
            f"[it {it:>3}] pol {update_stats['ppo/policy_loss']:+.3f} "
            f"val {update_stats['ppo/value_loss']:.3f} "
            f"ent {update_stats['ppo/entropy']:.2f} "
            f"kl {update_stats.get('ppo/approx_kl', 0.0):+.3f} "
            f"clip {update_stats['ppo/clipfrac']:.2f} "
            f"| collapse {mc:.2f} "
            f"first5 {(sum(first5_window)/len(first5_window) if first5_window else 0.0):.2f} "
            f"shape {shape_eta:.3f}"
        )

        # Snapshot to pool.
        if args.snapshot_every > 0 and it % args.snapshot_every == 0:
            pool.add(net.state_dict())
            snap_path = os.path.join(pool_dir, f"snap_it{it}.pt")
            torch.save({"policy_state": net.state_dict()}, snap_path)

        if args.save_every > 0 and it % args.save_every == 0:
            ck = os.path.join(models_dir, f"policy_it{it}.pt")
            torch.save({"policy_state": net.state_dict(), "opt_state": trainer.opt.state_dict()}, ck)
            print(f"  saved {ck}")

        if args.bench_every > 0 and it % args.bench_every == 0:
            bot = PVBot(net, device=device, temperature=0.0)
            res_rand = evaluate(bot, RandomBot(seed=it), n_games=args.bench_games)
            res_grdy = evaluate(bot, GreedyLargestBot(seed=it), n_games=args.bench_games)
            logger.log(
                iteration=it,
                **{f"bench/vs_random/{k}": v for k, v in res_rand.as_dict().items()},
                **{f"bench/vs_greedy/{k}": v for k, v in res_grdy.as_dict().items()},
            )
            print(
                f"  bench@{it}: vs random win={res_rand.win_rate:.2f} diff={res_rand.mean_score_diff:+.1f} | "
                f"vs greedy win={res_grdy.win_rate:.2f} diff={res_grdy.mean_score_diff:+.1f}"
            )

    final_path = os.path.join(models_dir, "policy_final.pt")
    torch.save({"policy_state": net.state_dict(), "opt_state": trainer.opt.state_dict()}, final_path)
    print(f"PPO training done. Final: {final_path}")


if __name__ == "__main__":
    main()
