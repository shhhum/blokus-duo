"""Phase A training loop: mini-batch REINFORCE self-play with proper benchmarks.

Changes from the original `train.py`:

- Terminal reward is only written to the **last** step of each player's
  trajectory (no more smearing of R across every step).
- Updates are mini-batched across `--batch-eps` self-play games so the
  cross-trajectory baseline in `REINFORCE.build_batch_loss` is meaningful.
- The turn plane is now zeroed when channels are POV-swapped, so the agent
  always sees "current player view".
- Periodic evaluation against fixed `RandomBot` and `GreedyLargestBot`
  opponents, plus a `mode_collapse_score` alarm on the first-move distribution
  in the last 50 games.
- Both replay JSONs and a `metrics.jsonl` are written to the run directory.
"""

from __future__ import annotations

import argparse
import os
import json
import random
import time
from collections import deque
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from blokus.core.env_fast import BlokusDuoEnvFast as BlokusDuoEnv
from blokus.nn.agent_reinforce import REINFORCE, Step, select_action
from blokus.agents.policy_bot import PolicyBot
from blokus.agents.random_bot import RandomBot
from blokus.agents.greedy_bot import GreedyLargestBot
from blokus.evaluation.benchmarks import evaluate
from blokus.evaluation.metrics import MetricsLogger, mode_collapse_score


PIECE_SIZES = [1, 2, 3, 3, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5]


def pick_device(device_arg: str) -> str:
    if device_arg and device_arg.lower() != "auto":
        return device_arg.lower()
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def obs_to_planes(board: List[List[int]], current_player: int) -> np.ndarray:
    """3 POV-normalised planes: own stones, opp stones, zero plane.

    Channel 0 is always the current player. The "turn" plane is zeroed because,
    after the swap, every observation already represents "my move now".
    """
    size = 14
    p0 = [[1 if board[y][x] == 1 else 0 for x in range(size)] for y in range(size)]
    p1 = [[1 if board[y][x] == 2 else 0 for x in range(size)] for y in range(size)]
    if current_player == 0:
        own, opp = p0, p1
    else:
        own, opp = p1, p0
    zero = [[0 for _ in range(size)] for _ in range(size)]
    return np.array([own, opp, zero], dtype=np.float32)


def self_play_episode(
    agent: REINFORCE, seed: int, device: str
) -> Tuple[List[Step], List[Step], Dict[str, Any]]:
    env = BlokusDuoEnv(seed=seed)
    env.reset(seed=seed)

    traj0: List[Step] = []
    traj1: List[Step] = []
    replay: Dict[str, Any] = {
        "meta": {"board_size": env.size, "players": 2, "seed": seed},
        "states": [],
    }

    while not env.is_terminal():
        legal = env.legal_moves(env.turn)
        planes = obs_to_planes(env.board, env.turn)
        if not legal:
            idx, logp, ent, _probs = None, None, None, None
            move = None
        else:
            idx, logp, ent, _probs = select_action(agent.policy, planes, legal, device=device)
            move = legal[idx]

        prev_turn = env.turn
        _, rewards, done, _ = env.step(move)

        # No reward smearing here: per-step reward stays 0; we'll set the
        # terminal reward on the *last* step of each trajectory after the loop.
        if logp is not None:
            step = Step(logp=logp, entropy=ent, reward=0.0)
            if prev_turn == 0:
                traj0.append(step)
            else:
                traj1.append(step)

        last = env.move_history[-1]
        replay["states"].append(
            {
                "board": [row[:] for row in env.board],
                "scores": env.scores[:],
                "turn": last["player"],
                "action": last["action"],
            }
        )

    if traj0:
        traj0[-1].reward = float(rewards[0])
    if traj1:
        traj1[-1].reward = float(rewards[1])

    replay["meta"]["final_scores"] = env.scores[:]
    return traj0, traj1, replay


def save_replay(replay_dir: str, replay: Dict[str, Any], ep: int) -> str:
    os.makedirs(replay_dir, exist_ok=True)
    path = os.path.join(replay_dir, f"game_{ep:05d}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(replay, f, ensure_ascii=False, indent=2)
    return path


def save_checkpoint(models_dir: str, agent: REINFORCE, ep: int) -> str:
    os.makedirs(models_dir, exist_ok=True)
    path = os.path.join(models_dir, f"policy_ep{ep}.pt")
    torch.save(
        {"policy_state": agent.policy.state_dict(), "opt_state": agent.opt.state_dict()},
        path,
    )
    return path


def load_checkpoint_if_any(agent: REINFORCE, resume_path: str, device: str) -> int:
    if not resume_path:
        return 0
    ckpt = torch.load(resume_path, map_location=device)
    resumed_ep = 0
    try:
        agent.policy.load_state_dict(ckpt["policy_state"])
        agent.opt.load_state_dict(ckpt["opt_state"])
    except (KeyError, TypeError):
        agent.policy.load_state_dict(ckpt)
    base = os.path.basename(resume_path)
    if "ep" in base:
        try:
            resumed_ep = int(base.split("ep")[-1].split(".")[0])
        except ValueError:
            resumed_ep = 0
    return resumed_ep


def _first_move_key(replay: Dict[str, Any]) -> Tuple:
    if not replay["states"]:
        return ("empty",)
    a = replay["states"][0]["action"]
    if a == "pass":
        return ("pass",)
    return (a["piece_id"], a["orient_idx"], a["x"], a["y"])


def _first5_piece_size(replay: Dict[str, Any], player: int) -> float:
    pids: List[int] = []
    for s in replay["states"]:
        if s["turn"] != player:
            continue
        if s["action"] == "pass":
            continue
        pids.append(s["action"]["piece_id"])
        if len(pids) == 5:
            break
    if not pids:
        return 0.0
    return sum(PIECE_SIZES[p] for p in pids) / len(pids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--out", type=str, default="runs")
    ap.add_argument("--device", type=str, default="auto", help="cpu | cuda | mps | auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--batch-eps", type=int, default=16, help="Episodes per gradient step")
    ap.add_argument("--entropy-coef-start", type=float, default=0.02)
    ap.add_argument("--entropy-coef-end", type=float, default=0.005)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--save-replays-every", type=int, default=25,
                    help="Save 1 replay every N episodes (0 = save all).")
    ap.add_argument("--bench-every", type=int, default=200, help="Run fixed-opponent benchmark every N episodes")
    ap.add_argument("--bench-games", type=int, default=20)
    ap.add_argument("--resume", type=str, default="")
    args = ap.parse_args()

    device = pick_device(args.device)
    print(f"Using device: {device}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    run_dir = os.path.join(args.out, time.strftime("%Y%m%d_%H%M%S"))
    replays_dir = os.path.join(run_dir, "replays")
    models_dir = os.path.join(run_dir, "models")
    os.makedirs(replays_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    agent = REINFORCE(
        lr=args.lr,
        device=device,
        gamma=args.gamma,
        entropy_coef=args.entropy_coef_start,
    )

    start_ep = 0
    if args.resume:
        print(f"Resuming from: {args.resume}")
        start_ep = load_checkpoint_if_any(agent, args.resume, device)
        if start_ep > 0:
            print(f"Detected resume episode: {start_ep}")

    logger = MetricsLogger(run_dir)
    # Save args next to metrics for reproducibility.
    with open(os.path.join(run_dir, "args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    # Sliding window of recent first-move keys → mode-collapse alarm.
    first_moves_window: deque = deque(maxlen=50)
    score_window: deque = deque(maxlen=50)
    first5_window: deque = deque(maxlen=50)

    total_eps = args.episodes
    batch_trajs: List[List[Step]] = []
    batch_metas: List[Dict[str, Any]] = []

    def emit_batch_update():
        if not batch_trajs:
            return
        # Anneal entropy coef linearly from start to end over total_eps.
        progress = min(1.0, (ep - start_ep) / max(1, total_eps))
        agent.entropy_coef = args.entropy_coef_start + progress * (args.entropy_coef_end - args.entropy_coef_start)
        loss, stats = agent.build_batch_loss(batch_trajs)
        agent.optimise(loss)
        logger.log(
            episode=ep,
            batch_size=len(batch_trajs),
            entropy_coef=agent.entropy_coef,
            **{f"train/{k}": v for k, v in stats.items()},
            **{f"window/{k}": v for k, v in {
                "mode_collapse": mode_collapse_score(first_moves_window),
                "mean_score_diff": (sum(score_window) / len(score_window)) if score_window else 0.0,
                "mean_first5_size": (sum(first5_window) / len(first5_window)) if first5_window else 0.0,
            }.items()},
        )
        print(
            f"[ep {ep}] loss {stats['loss']:+.3f} pol {stats['policy_loss']:+.3f} ent {stats['entropy']:.3f} "
            f"adv-std {stats['advantage_std']:.2f} base {stats['baseline']:+.2f} "
            f"| collapse {mode_collapse_score(first_moves_window):.2f} "
            f"first5 {(sum(first5_window) / len(first5_window) if first5_window else 0.0):.2f}"
        )
        batch_trajs.clear()
        batch_metas.clear()

    for k in range(1, total_eps + 1):
        ep = start_ep + k
        traj0, traj1, replay = self_play_episode(agent, seed=args.seed + ep, device=device)
        batch_trajs.append(traj0)
        batch_trajs.append(traj1)
        batch_metas.append({"replay": replay})

        first_moves_window.append(_first_move_key(replay))
        s0, s1 = replay["meta"]["final_scores"]
        score_window.append(s0 - s1)
        first5_window.append(_first5_piece_size(replay, player=0))

        if args.save_replays_every <= 0 or ep % args.save_replays_every == 0:
            save_replay(replays_dir, replay, ep)

        if len(batch_metas) >= args.batch_eps:
            emit_batch_update()

        if args.save_every > 0 and ep % args.save_every == 0:
            ck = save_checkpoint(models_dir, agent, ep)
            print(f"  saved checkpoint {ck}")

        if args.bench_every > 0 and ep % args.bench_every == 0:
            bot = PolicyBot(agent.policy, device=device, temperature=0.0)
            res_rand = evaluate(bot, RandomBot(seed=ep), n_games=args.bench_games)
            res_grdy = evaluate(bot, GreedyLargestBot(seed=ep), n_games=args.bench_games)
            logger.log(
                episode=ep,
                **{f"bench/vs_random/{k}": v for k, v in res_rand.as_dict().items()},
                **{f"bench/vs_greedy/{k}": v for k, v in res_grdy.as_dict().items()},
            )
            print(
                f"  bench@{ep}: vs random win={res_rand.win_rate:.2f} diff={res_rand.mean_score_diff:+.1f} | "
                f"vs greedy win={res_grdy.win_rate:.2f} diff={res_grdy.mean_score_diff:+.1f}"
            )

    # Flush any remaining batch.
    if batch_trajs:
        ep = start_ep + total_eps
        emit_batch_update()

    final_path = os.path.join(models_dir, "policy_final.pt")
    torch.save(
        {"policy_state": agent.policy.state_dict(), "opt_state": agent.opt.state_dict()},
        final_path,
    )
    print(f"Training complete. Final checkpoint: {final_path}")
    print(f"Replays in: {replays_dir}")


if __name__ == "__main__":
    main()
