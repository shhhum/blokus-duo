"""Phase C training: AlphaZero-style MCTS + replay buffer + arena promotion.

Per iteration:
1. Run `--selfplay-eps` self-play games using MCTS with `--sims` simulations
   per move, recording `(planes, π_mcts, legal_moves, z)` triples.
2. Push samples into a fixed-size replay buffer.
3. Sample `--train-steps` minibatches from the buffer and apply
   `(z - v)^2 + cross_entropy(π_mcts, π_θ)` loss.
4. Every `--arena-every` iterations, run an arena between the latest network
   and the current "best" network. If latest wins ≥ `--promote-threshold`,
   promote it (save as best, add prior best to opponent pool).
5. Every `--elo-every` iterations, run a round-robin tournament among the
   pool + latest + best and log Elo.

This is single-process (no multiprocessing workers). On a Mac CPU the
realistic regime is small `--sims` (50–100) and small minibatches; this
training loop is portable to a GPU box without changes.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from blokus.agents.greedy_bot import GreedyLargestBot
from blokus.agents.pv_bot import PVBot
from blokus.agents.random_bot import RandomBot
from blokus.search.mcts import MCTS, pick_action, policy_target
from blokus.evaluation.benchmarks import evaluate
from blokus.evaluation.elo import elo_summary, tournament_elo
from blokus.core.encoding import MAX_CELLS, PLANE_COUNT, moves_to_tensors, state_to_planes
from blokus.core.env_fast import BlokusDuoEnvFast as BlokusDuoEnv
from blokus.evaluation.metrics import MetricsLogger
from blokus.nn.nets import NetConfig, PolicyValueNet


def pick_device(name: str) -> str:
    if name and name.lower() != "auto":
        return name.lower()
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ----------------------------- replay sample ----------------------------- #
class Sample:
    __slots__ = ("planes", "piece_ids", "orient_ids", "cell_flat", "cell_count", "pi", "z")

    def __init__(
        self,
        planes: np.ndarray,
        piece_ids: np.ndarray,
        orient_ids: np.ndarray,
        cell_flat: np.ndarray,
        cell_count: np.ndarray,
        pi: np.ndarray,
        z: float,
    ) -> None:
        self.planes = planes
        self.piece_ids = piece_ids
        self.orient_ids = orient_ids
        self.cell_flat = cell_flat
        self.cell_count = cell_count
        self.pi = pi
        self.z = z


# ----------------------------- self-play ----------------------------- #
def selfplay_one_game(
    mcts: MCTS,
    seed: int,
    temperature_moves: int = 10,
) -> Tuple[List[Sample], Dict[str, Any]]:
    env = BlokusDuoEnv(seed=seed)
    env.reset(seed=seed)
    samples: List[Sample] = []
    move_n = 0
    rng = np.random.default_rng(seed)

    while not env.is_terminal():
        cur = env.turn
        legal = env.legal_moves(cur)
        if not legal:
            env.step(None)
            continue
        root = mcts.run(env, cur)
        pi = policy_target(root)  # over the same `legal` ordering MCTS used
        # MCTS uses the legal-move list returned by `env.legal_moves(cur)` for
        # the root, so the indexing matches.
        T = 1.0 if move_n < temperature_moves else 0.0
        idx = pick_action(root, temperature=T, rng=rng)

        # Encode the state for replay.
        planes = state_to_planes(env, cur)
        piece_ids, orient_ids, cell_flat, cell_count = moves_to_tensors(env, legal)
        samples.append(Sample(planes, piece_ids, orient_ids, cell_flat, cell_count, pi, z=0.0))

        env.step(legal[idx])
        move_n += 1

    s0, s1 = env.scores
    z0 = 1.0 if s0 > s1 else (-1.0 if s0 < s1 else 0.0)
    # Each sample stores `z` from the perspective of the player who acted.
    # The player who acted at sample i is determined by env.move_history[i].
    for i, m in enumerate(env.move_history):
        if i >= len(samples):
            break
        # `pass` actions don't produce samples so the indexing is off; rebuild.
    # Simpler: iterate replay history pruning passes to align.
    history_player = [h["player"] for h in env.move_history if h["action"] != "pass"]
    assert len(history_player) == len(samples), (len(history_player), len(samples))
    for s, p in zip(samples, history_player):
        s.z = z0 if p == 0 else -z0

    return samples, {"scores": env.scores[:], "moves": len(samples)}


# ----------------------------- training step ----------------------------- #
def _build_train_batch(
    samples: List[Sample],
    indices: np.ndarray,
    device: str,
) -> Dict[str, torch.Tensor]:
    sel = [samples[i] for i in indices]
    B = len(sel)
    H = sel[0].planes.shape[1]
    W = sel[0].planes.shape[2]
    M_max = max(s.piece_ids.shape[0] for s in sel)

    planes = np.zeros((B, PLANE_COUNT, H, W), dtype=np.float32)
    piece = np.zeros((B, M_max), dtype=np.int64)
    orient = np.zeros((B, M_max), dtype=np.int64)
    cflat = np.zeros((B, M_max, MAX_CELLS), dtype=np.int64)
    ccount = np.zeros((B, M_max), dtype=np.int64)
    legal = np.zeros((B, M_max), dtype=bool)
    pi = np.zeros((B, M_max), dtype=np.float32)
    z = np.zeros((B,), dtype=np.float32)

    for i, s in enumerate(sel):
        M = s.piece_ids.shape[0]
        planes[i] = s.planes
        piece[i, :M] = s.piece_ids
        orient[i, :M] = s.orient_ids
        cflat[i, :M] = s.cell_flat
        ccount[i, :M] = s.cell_count
        legal[i, :M] = True
        pi[i, :M] = s.pi
        z[i] = s.z
    return {
        "planes": torch.from_numpy(planes).to(device),
        "piece": torch.from_numpy(piece).to(device),
        "orient": torch.from_numpy(orient).to(device),
        "cflat": torch.from_numpy(cflat).to(device),
        "ccount": torch.from_numpy(ccount).to(device),
        "legal": torch.from_numpy(legal).to(device),
        "pi": torch.from_numpy(pi).to(device),
        "z": torch.from_numpy(z).to(device),
    }


def az_loss(
    net: PolicyValueNet,
    batch: Dict[str, torch.Tensor],
    weight_decay: float = 1e-4,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    logits, value = net(
        batch["planes"], batch["piece"], batch["orient"],
        batch["cflat"], batch["ccount"], batch["legal"],
    )
    log_probs = F.log_softmax(logits, dim=-1)
    # cross_entropy(pi, p_theta) with masking. pi is 0 outside legal anyway.
    # log_probs at padded positions are -inf but pi there is 0; 0 * (-inf) = NaN.
    # Mask log_probs to 0 at padded positions: contribution is 0 * 0 = 0.
    log_probs_safe = log_probs.masked_fill(~batch["legal"], 0.0)
    policy_loss = -(batch["pi"] * log_probs_safe).sum(dim=-1).mean()
    value_loss = F.mse_loss(value, batch["z"])
    # Tiny L2 weight decay (kept out of optimiser so we can tune it cheaply).
    l2 = sum((p * p).sum() for p in net.parameters() if p.requires_grad)
    loss = policy_loss + value_loss + weight_decay * l2
    return loss, {
        "az/loss": float(loss.item()),
        "az/policy_loss": float(policy_loss.item()),
        "az/value_loss": float(value_loss.item()),
    }


# --------------------------------- main --------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=50)
    ap.add_argument("--selfplay-eps", type=int, default=8)
    ap.add_argument("--sims", type=int, default=64)
    ap.add_argument("--train-steps", type=int, default=32)
    ap.add_argument("--minibatch-size", type=int, default=64)
    ap.add_argument("--buffer-size", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--n-blocks", type=int, default=6)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--c-puct", type=float, default=1.5)
    ap.add_argument("--dirichlet-alpha", type=float, default=0.3)
    ap.add_argument("--dirichlet-eps", type=float, default=0.25)
    ap.add_argument("--temperature-moves", type=int, default=10)
    ap.add_argument("--arena-every", type=int, default=5)
    ap.add_argument("--arena-games", type=int, default=12)
    ap.add_argument("--arena-sims", type=int, default=64)
    ap.add_argument("--promote-threshold", type=float, default=0.55)
    ap.add_argument("--elo-every", type=int, default=10)
    ap.add_argument("--bench-every", type=int, default=5)
    ap.add_argument("--bench-games", type=int, default=12)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--out", type=str, default="runs_az")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--resume", type=str, default="")
    args = ap.parse_args()

    device = pick_device(args.device)
    print(f"AlphaZero-style training on device: {device}")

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
    net = PolicyValueNet(cfg).to(device)
    best_net = PolicyValueNet(cfg).to(device)
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        state = ckpt["policy_state"] if isinstance(ckpt, dict) and "policy_state" in ckpt else ckpt
        net.load_state_dict(state)
        print(f"Resumed from {args.resume}")
    best_net.load_state_dict(net.state_dict())

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    buffer: Deque[Sample] = deque(maxlen=args.buffer_size)
    pool: List[Tuple[str, Dict]] = []  # (name, state_dict)

    for it in range(1, args.iterations + 1):
        # --- self-play ---
        mcts_train = MCTS(
            net,
            device=device,
            sims=args.sims,
            c_puct=args.c_puct,
            dirichlet_alpha=args.dirichlet_alpha,
            dirichlet_eps=args.dirichlet_eps,
            add_dirichlet_at_root=True,
        )
        sp_start = time.time()
        for k in range(args.selfplay_eps):
            samples, meta = selfplay_one_game(
                mcts_train,
                seed=args.seed + it * 7919 + k,
                temperature_moves=args.temperature_moves,
            )
            for s in samples:
                buffer.append(s)
        sp_dur = time.time() - sp_start

        # --- train ---
        train_stats = {"az/loss": 0.0, "az/policy_loss": 0.0, "az/value_loss": 0.0}
        n_updates = 0
        if len(buffer) >= args.minibatch_size:
            net.train()
            for _ in range(args.train_steps):
                idx = np.random.choice(len(buffer), size=args.minibatch_size, replace=False)
                batch = _build_train_batch(list(buffer), idx, device)
                loss, stats = az_loss(net, batch, weight_decay=args.weight_decay)
                if not torch.isfinite(loss):
                    opt.zero_grad()
                    continue
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                for k_, v in stats.items():
                    train_stats[k_] += v
                n_updates += 1
            if n_updates:
                for k_ in train_stats:
                    train_stats[k_] /= n_updates

        logger.log(iteration=it, selfplay_dur_s=sp_dur, buffer=len(buffer),
                   n_updates=n_updates, **train_stats)
        print(
            f"[it {it:>3}] sp {sp_dur:5.1f}s buf {len(buffer):5d} "
            f"loss {train_stats['az/loss']:.3f} "
            f"pi {train_stats['az/policy_loss']:.3f} "
            f"v {train_stats['az/value_loss']:.3f}"
        )

        # --- bench ---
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

        # --- arena: promote latest if it beats `best` ---
        if args.arena_every > 0 and it % args.arena_every == 0:
            mcts_a = MCTS(net, device=device, sims=args.arena_sims, add_dirichlet_at_root=False)
            mcts_b = MCTS(best_net, device=device, sims=args.arena_sims, add_dirichlet_at_root=False)
            bot_latest = _MCTSBot(mcts_a)
            bot_best = _MCTSBot(mcts_b)
            res = evaluate(bot_latest, bot_best, n_games=args.arena_games)
            promoted = res.win_rate >= args.promote_threshold
            logger.log(iteration=it, **{f"arena/{k}": v for k, v in res.as_dict().items()},
                       **{"arena/promoted": float(promoted)})
            print(
                f"  arena@{it}: win={res.win_rate:.2f} diff={res.mean_score_diff:+.1f} "
                f"{'PROMOTED' if promoted else 'kept best'}"
            )
            if promoted:
                # Move current best into the pool, latest becomes the new best.
                snap_name = f"best_it{it - args.arena_every}"
                snap_path = os.path.join(pool_dir, f"{snap_name}.pt")
                torch.save({"policy_state": best_net.state_dict()}, snap_path)
                pool.append((snap_name, {k: v.detach().cpu().clone() for k, v in best_net.state_dict().items()}))
                best_net.load_state_dict(net.state_dict())
                # Save new best.
                torch.save({"policy_state": best_net.state_dict()}, os.path.join(models_dir, f"best_it{it}.pt"))

        # --- elo ---
        if args.elo_every > 0 and it % args.elo_every == 0 and pool:
            # Construct named bots: latest, best, plus pool snapshots.
            named: List[Tuple[str, Any]] = []
            named.append(("latest", PVBot(net, device=device, temperature=0.5)))
            named.append(("best", PVBot(best_net, device=device, temperature=0.5)))
            for nm, st in pool[-4:]:
                clone = copy.deepcopy(net).to(device)
                clone.load_state_dict({k: v.to(device) for k, v in st.items()})
                clone.eval()
                named.append((nm, PVBot(clone, device=device, temperature=0.5)))
            table = tournament_elo(named, n_games_per_pair=2)
            elo_log = {f"elo/{name}": e.rating for name, e in table.items()}
            logger.log(iteration=it, **elo_log)
            print("  Elo:\n" + elo_summary(table))

        if args.save_every > 0 and it % args.save_every == 0:
            ck = os.path.join(models_dir, f"policy_it{it}.pt")
            torch.save({"policy_state": net.state_dict(), "opt_state": opt.state_dict()}, ck)

    torch.save({"policy_state": net.state_dict(), "opt_state": opt.state_dict()},
               os.path.join(models_dir, "policy_final.pt"))
    torch.save({"policy_state": best_net.state_dict()}, os.path.join(models_dir, "best_final.pt"))
    print("Phase C training complete.")


class _MCTSBot:
    """Adapter so an MCTS can be used as a `bot` in `benchmarks.evaluate`."""
    name = "mcts"

    def __init__(self, mcts: MCTS, temperature: float = 0.0) -> None:
        self.mcts = mcts
        self.temperature = temperature

    def choose(self, env, player, legal):
        if not legal:
            return None
        root = self.mcts.run(env, player)
        if root.N is None or len(root.N) == 0:
            return None
        if self.temperature <= 1e-6:
            idx = int(np.argmax(root.N))
        else:
            counts = root.N.astype(np.float64) ** (1.0 / self.temperature)
            probs = counts / counts.sum()
            idx = int(np.random.choice(len(probs), p=probs))
        return root.legal_moves[idx]


if __name__ == "__main__":
    main()
