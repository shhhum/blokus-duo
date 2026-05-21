# Blokus Duo

A 14×14 Blokus Duo engine with a ladder of AI opponents — a classical
alpha-beta search engine and three generations of reinforcement-learning
agents — plus a browser game for playing against them.

## Layout

```
blokus/
  core/        game engine — rules, board, state encoding
  agents/      playable bots (the choose() interface)
  search/      alpha-beta and MCTS
  nn/          policy and policy-value networks
  training/    REINFORCE, PPO, and AlphaZero pipelines
  evaluation/  benchmarks, Elo tournaments, metrics
  server/      the human-vs-AI web app (+ web/ UI)
data/          a sample game record
tools/         standalone piece-shape viewer
runs/          training output — reinforce/, ppo/, alphazero/
```

## Play against the AI

```bash
./play.sh
```

Builds an isolated `.venv-server` (reuses system torch, pins `numpy<2`), starts
the local server, and opens the game at <http://127.0.0.1:8000/>.

Opponents are ranked by **measured** strength — the tier reflects benchmarked
results, not which algorithm produced the bot:

| Tier | Opponent | What it is |
|:----:|----------|------------|
| ★★★★★ | Grandmaster | Iterative-deepening alpha-beta; solves the endgame exactly |
| ★★★★ | Strategist | 3-ply alpha-beta with a positional evaluation |
| ★★★ | Apprentice · REINFORCE | 2-ply search · Phase A policy net |
| ★★ | Greedy · PPO · AlphaZero | Largest-piece heuristic · Phase B / C nets |
| ★ | Random | Any legal move |

The Phase D search ladder (Apprentice / Strategist / Grandmaster) is a single
engine — difficulty is pure configuration, no training involved. See
[`blokus/agents/alphabeta_bot.py`](blokus/agents/alphabeta_bot.py) and the
opponent catalog in [`blokus/server/catalog.py`](blokus/server/catalog.py).

## Training & evaluation

Run with a Python that has `torch` and `numpy<2` (e.g. `.venv-server/bin/python`
once `play.sh` has built it):

```bash
python -m blokus.training.train        # Phase A · REINFORCE
python -m blokus.training.train_ppo    # Phase B · PPO
python -m blokus.training.train_az     # Phase C · AlphaZero

python -m blokus.evaluation.eval_phase_d ladder   # Phase D Elo ladder
python -m blokus.evaluation.eval_compare          # cross-phase comparison
```
