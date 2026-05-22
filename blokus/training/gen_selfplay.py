"""Self-play data generation for the Phase D.2 learned evaluation.

Plays alpha-beta self-play games in parallel across CPU cores and labels every
position with the game's final score margin, from that position's
side-to-move point of view. The output is a compressed ``.npz`` of encoded
board features and value labels for supervised training of the eval network.

    python -m blokus.training.gen_selfplay --games 4000 --out runs/nnue/data.npz

Run with the server venv (numpy):

    .venv-server/bin/python -u -m blokus.training.gen_selfplay
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from typing import List, Tuple

import numpy as np

from blokus.agents.alphabeta_bot import AlphaBetaBot
from blokus.core.encoding import state_to_planes
from blokus.core.env_fast import BlokusDuoEnvFast

# A position's value label is the final score margin / SCALE, clipped to
# [-1, 1]. Blokus Duo games almost always finish within ~40 cells of margin.
_LABEL_SCALE = 40.0


def _play_one(seed: int) -> Tuple[List[np.ndarray], List[float]]:
    """Play one self-play game; return (per-ply planes, per-ply value labels)."""
    env = BlokusDuoEnvFast(seed=seed)
    env.reset(seed=seed)
    # Two 2-ply searchers with softmax temperature, so the games — and the
    # positions they visit — are varied rather than near-identical.
    bots = {
        0: AlphaBetaBot(depth=2, top_k=16, root_top_k=22, temperature=0.8,
                        seed=seed * 2 + 1),
        1: AlphaBetaBot(depth=2, top_k=16, root_top_k=22, temperature=0.8,
                        seed=seed * 2 + 2),
    }
    planes: List[np.ndarray] = []
    movers: List[int] = []
    while not env.is_terminal():
        player = env.turn
        legal = env.legal_moves(player)
        if legal:
            planes.append(state_to_planes(env, player).astype(np.float16))
            movers.append(player)
        env.step(bots[player].choose(env, player, legal))

    margin = env.scores[0] - env.scores[1]
    labels = []
    for player in movers:
        diff = margin if player == 0 else -margin
        labels.append(max(-1.0, min(1.0, diff / _LABEL_SCALE)))
    return planes, labels


def _worker(task: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Play a batch of games; return stacked (features, labels)."""
    base_seed, n_games = task
    all_planes: List[np.ndarray] = []
    all_labels: List[float] = []
    for g in range(n_games):
        planes, labels = _play_one(base_seed + g)
        all_planes.extend(planes)
        all_labels.extend(labels)
    if not all_planes:
        return np.zeros((0,), dtype=np.float16), np.zeros((0,), dtype=np.float32)
    return (np.stack(all_planes).astype(np.float16),
            np.array(all_labels, dtype=np.float32))


def main() -> None:
    ap = argparse.ArgumentParser(description="NNUE self-play data generation")
    ap.add_argument("--games", type=int, default=4000)
    ap.add_argument("--out", default="runs/nnue/data.npz")
    ap.add_argument("--workers", type=int, default=0,
                    help="0 = use every CPU core")
    args = ap.parse_args()

    workers = args.workers or (os.cpu_count() or 4)
    per, leftover = divmod(args.games, workers)
    tasks = []
    seed = 1
    for w in range(workers):
        n = per + (1 if w < leftover else 0)
        if n:
            tasks.append((seed, n))
        seed += (n + 1) * 8   # spaced so per-game seeds never collide

    print("Generating %d games on %d workers ..." % (args.games, workers),
          flush=True)
    t0 = time.time()
    with mp.Pool(workers) as pool:
        results = pool.map(_worker, tasks)

    X = np.concatenate([r[0] for r in results if r[0].size], axis=0)
    y = np.concatenate([r[1] for r in results if r[1].size], axis=0)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, X=X, y=y)
    print("  %d positions from %d games in %.0fs -> %s"
          % (len(y), args.games, time.time() - t0, args.out), flush=True)
    print("  label mean=%+.3f  std=%.3f  feature shape=%s"
          % (float(y.mean()), float(y.std()), X.shape[1:]))


if __name__ == "__main__":
    main()
