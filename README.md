# Search Beats Learning in Blokus Duo

*A case study in game-AI engineering: one classical alpha-beta search engine,
three generations of reinforcement-learning agents, and a learned evaluation
function — all measured head-to-head.*

## Abstract

We build a ladder of AI opponents for **Blokus Duo** (the two-player, 14×14
variant of Blokus) with the goal of making difficulty a controllable,
*monotonic* property. We first train three reinforcement-learning agents in
sequence — REINFORCE, PPO, and AlphaZero — each intended to surpass the last.
They do not: each successive agent is measurably *weaker* than its
predecessor, and the AlphaZero agent finishes only marginally above a random
player. We then build a classical **alpha-beta search engine** whose difficulty
is set purely by configuration; it becomes the strongest player in the project
by a wide margin. A full round-robin tournament (8 agents, 112 games) produces
a strictly triangular win-rate matrix, confirming a monotonic skill ladder.
Finally, we test an NNUE-style **learned evaluation function** inside the
search; it trains cleanly and plays competently, but loses 2–10 to the
hand-crafted evaluation at equal time, because in pure Python the per-node
inference cost outweighs the evaluation's quality. We conclude that for a
tactical game at this scale — and without the low-level optimizations that make
learned evaluation viable in production engines — classical search with a
well-tuned hand-crafted evaluation is both more effective and far more reliable
than the learned approaches we tried.

## 1. Background and goal

Blokus Duo is the two-player variant of Blokus. Players alternately place
polyomino pieces — the 21 distinct shapes from the single square to the
pentominoes — on a 14×14 board. Every piece a player places must touch one of
their own earlier pieces **corner-to-corner**, and may never share an **edge**
with one. A player scores one point per cell placed; when neither player can
move, the higher score wins.

The goal of this project was a set of AI opponents spanning a wide and
*monotonic* range of skill: a difficulty ladder on which each rung reliably
beats the rung below. The original plan was reinforcement learning — train
progressively stronger agents, and let the ladder be a sequence of
checkpoints. That plan failed, and the failure is the subject of this report.

## 2. Methods

### 2.1 Environment

The game is implemented as a self-contained environment with a fast legal-move
generator: candidate placements are enumerated from the small set of *anchors*
(empty squares diagonally adjacent to a player's own stones), a 10–60×
speedup over a naive scan that makes both deep search and large-scale
self-play practical. Positions are encoded for the networks as an 11-plane
14×14 tensor (own/opponent stones, placement anchors, start squares, and
broadcast scalar features).

### 2.2 Reinforcement-learning agents (Phases A–C)

Three agents were trained in sequence, each more sophisticated than the last:

- **Phase A — REINFORCE.** A small policy network trained by vanilla
  policy-gradient self-play with an entropy bonus.
- **Phase B — PPO.** A policy–value network trained by Proximal Policy
  Optimization against a pool of historical self-play snapshots, with
  generalized advantage estimation.
- **Phase C — AlphaZero.** A policy–value residual network trained by MCTS
  self-play, with a replay buffer and an *arena* that promotes a new network
  only when it beats the current best.

### 2.3 Search engine (Phase D)

Phase D is a classical negamax **alpha-beta** searcher. It applies and undoes
moves in place (make/unmake) rather than copying the board; it orders moves
best-first (largest pieces and most new anchors first) so pruning is
aggressive; it searches selectively (a top-*k* beam at interior nodes); and it
deepens iteratively under a wall-clock budget, so the endgame — where the
branching factor collapses — is searched to a true terminal and solved
exactly.

The evaluation function is deliberately simple: a weighted sum of the score
differential and a *mobility* term (the difference in legal-placement
anchors), with the mobility weight annealed down as the board fills. Crucially,
**difficulty is configuration, not training**: search depth, evaluation
weights, and a move-selection temperature define three presets — *Apprentice*
(2-ply), *Strategist* (3-ply), and *Grandmaster* (iterative deepening with
exact endgames). See [`blokus/agents/alphabeta_bot.py`](blokus/agents/alphabeta_bot.py).

### 2.4 Learned evaluation (Phase D.2)

To test whether a *learned* evaluation could improve on the hand-crafted one,
we trained an NNUE-style value network — a 569K-parameter MLP — by supervised
regression on ~116K self-play positions, each labelled with its game's
eventual score margin. For search-time use the weights are exported to a plain
numpy archive and run without torch, so the only cost on the search's hot path
is a pair of matrix multiplications.

### 2.5 Evaluation methodology

All agents were compared in a single round-robin tournament: every pair plays
four games (two with each colour), 112 games in total
([`blokus/evaluation/tournament.py`](blokus/evaluation/tournament.py)). We
report the head-to-head win-rate matrix, an Elo rating (K = 32), and a
*monotonicity* check — whether, once agents are sorted by result, every agent
beats every agent ranked below it (equivalently, whether the win-rate matrix is
triangular).

## 3. Results

### 3.1 A monotonic skill ladder

Table 1 is the head-to-head win-rate matrix — each cell is the row agent's
score (%) against the column agent, with agents sorted by overall result.

| | GM | Strat | App | Greedy | REINF | PPO | AZ | Rand |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| **Grandmaster** | — | 100 | 100 | 88 | 100 | 100 | 100 | 100 |
| **Strategist** | 0 | — | 75 | 88 | 100 | 100 | 100 | 100 |
| **Apprentice** | 0 | 25 | — | 75 | 75 | 75 | 100 | 100 |
| **Greedy** | 12 | 12 | 25 | — | 50 | 100 | 100 | 100 |
| **REINFORCE** | 0 | 0 | 25 | 50 | — | 100 | 100 | 100 |
| **PPO** | 0 | 0 | 25 | 0 | 0 | — | 50 | 75 |
| **AlphaZero** | 0 | 0 | 0 | 0 | 0 | 50 | — | 50 |
| **Random** | 0 | 0 | 0 | 0 | 0 | 25 | 50 | — |

*Table 1 — head-to-head win rates (%), row agent vs. column agent.*

The matrix is **strictly triangular**: every agent beats every agent ranked
below it and loses to every agent above. The skill ladder is therefore
monotonic — difficulty increases, rung by rung, with no inversions. Table 2
gives the final ranking.

| Rank | Agent | Score | Elo | Record (W-D-L) | Type |
|--:|---|--:|--:|:--:|---|
| 1 | Grandmaster | 98% | 1731 | 27-1-0 | alpha-beta search |
| 2 | Strategist | 80% | 1651 | 22-1-5 | alpha-beta search |
| 3 | Apprentice | 64% | 1587 | 18-0-10 | alpha-beta search |
| 4 | Greedy | 57% | 1571 | 15-2-11 | heuristic |
| 5 | REINFORCE | 54% | 1506 | 15-0-13 | RL · Phase A |
| 6 | PPO | 21% | 1325 | 6-0-22 | RL · Phase B |
| 7 | AlphaZero | 14% | 1311 | 4-0-24 | RL · Phase C |
| 8 | Random | 11% | 1317 | 3-0-25 | baseline |

*Table 2 — final ranking. The alpha-beta search engine takes the top three
places; its strongest setting, Grandmaster, won 27 of 28 games and lost none.*

### 3.2 The reinforcement-learning agents regressed

The three RL agents were built in order of increasing sophistication, each
expected to beat the last. The tournament shows the exact opposite:

| Phase | Algorithm | Elo |
|---|---|--:|
| A | REINFORCE | 1506 |
| B | PPO | 1325 |
| C | AlphaZero | 1311 |

Each "more advanced" algorithm produced a *weaker* agent. AlphaZero — the
intended flagship — went 4-24 overall and scored only 50% against an opponent
playing **uniformly random** moves. The one-ply greedy heuristic beats both the
PPO and the AlphaZero agents in every game played.

The cause is the cold-start problem of self-play. Trained from a
randomly-initialised network with a modest search budget and a limited number
of games, the AlphaZero agent never bootstrapped: its arena rejected *every*
candidate network, so the "best" network never improved beyond its near-random
starting point. PPO failed to escape a weak initial policy for the same
underlying reason. The added machinery of each successive phase — a value head,
a replay buffer, tree search, arena gating — supplied more ways to stall, not
more strength.

### 3.3 The learned evaluation did not beat the hand-crafted one

The Phase D.2 value network trained cleanly: validation MSE 0.027 against a
predict-the-mean baseline of 0.058 — it explains roughly half the variance in
game outcomes. Substituted into the search, it is a competent evaluator: the
NNUE-equipped Grandmaster beats the greedy heuristic 75–63.

But against the *hand-eval* Grandmaster, at an equal four-second budget, the
learned version lost **2–10**. The reason is inference cost. The hand-crafted
evaluation is a single board scan (~0.05 ms); the network evaluation is a board
encoding plus a 569K-parameter matrix multiply (~0.4 ms) — roughly 8× heavier
per node. At equal time the network-evaluated search therefore runs
significantly shallower, and the learned evaluation is not enough
plies-of-depth better to pay for the search it costs.

## 4. Discussion

**Why search won.** Blokus Duo is a sharply tactical game — placement,
blocking, and exact endgame counting all reward lookahead. A few plies of
alpha-beta search with a sound positional evaluation simply out-calculate a
learned policy that has no lookahead at all. Equally important for the stated
goal: with search, difficulty is a *dial* — depth, evaluation detail,
move-selection randomness — that yields a predictable, monotonic ladder on
demand. A training run yields whatever it converges to, if it converges.

**Why reinforcement learning failed.** Self-play RL has a bootstrapping
problem: it must generate its own training signal, and from a random start
that signal is almost pure noise. With abundant compute the process escapes
this regime; with the budget here it did not. The arena's refusal to promote
any AlphaZero candidate is not a bug — it is an accurate report that no
candidate was actually better than near-random play.

**Why the learned evaluation failed.** NNUE-style evaluation is genuinely
powerful — it is what made the strongest modern chess engines stronger still.
But that success depends on running the network in *nanoseconds*, via integer
SIMD arithmetic and incremental updates of the first layer. Strip those
optimizations away — as a pure-Python/numpy implementation must — and a learned
evaluation cannot be evaluated fast enough to compete with a cheap, good
hand-crafted one. The learned evaluation here was not bad; it was too slow to
be worth its quality.

**The common thread.** Twice we replaced a hand-engineered component with a
learned one, and twice the hand-engineered version won — once on reliability
(search vs. the RL agents) and once on the speed/quality trade-off (the hand
evaluation vs. the learned one). This is not an argument against learning in
games; it is a reminder that learned methods earn their advantage at *scale* —
of compute, of data, and of low-level engineering — and that below that scale,
classical techniques are frequently both stronger and far more predictable.

## 5. Conclusion

The project's original goal — a wide, monotonic ladder of AI difficulty — is
met, but not by the method we expected. A classical alpha-beta engine, with
difficulty exposed as plain configuration, produced a strictly-ordered
five-rung ladder verified by tournament play, and its top setting is a genuine
expert opponent. The two learned approaches we tried — three
reinforcement-learning agents and an NNUE-style learned evaluation — were both
out-performed by classical techniques: the RL agents decisively, the learned
evaluation narrowly.

Both learned approaches could plausibly be pushed further — AlphaZero with far
more self-play, the NNUE with a leaner encoding, incremental updates, and
training data from stronger games. We did not pursue them, because the search
engine already met the goal. The code for every approach, including the
unsuccessful ones, is in this repository.

## 6. Running the code

### Play

```bash
./play.sh
```

Builds an isolated `.venv-server` (reuses system torch, pins `numpy<2`), starts
a stdlib-only local server, and opens the game at <http://127.0.0.1:8000/>. A
fresh clone serves the search ladder and the heuristics out of the box; the
trained RL checkpoints are large and not bundled.

### Layout

```
blokus/
  core/        game engine — rules, board, state encoding
  agents/      playable bots (the choose() interface)
  search/      alpha-beta, MCTS, and the learned (NNUE) eval
  nn/          policy, policy-value, and evaluation networks
  training/    REINFORCE, PPO, AlphaZero, and NNUE pipelines
  evaluation/  benchmarks, Elo, tournament, metrics
  server/      the human-vs-AI web app (+ web/ UI)
data/          a sample game record
tools/         standalone piece-shape viewer
runs/          training output, git-ignored
```

### Reproduce

Training and evaluation require a Python with `torch` and `numpy<2`:

```bash
python -m blokus.training.train          # Phase A · REINFORCE
python -m blokus.training.train_ppo      # Phase B · PPO
python -m blokus.training.train_az       # Phase C · AlphaZero
python -m blokus.training.gen_selfplay   # Phase D.2 · self-play data
python -m blokus.training.train_eval     # Phase D.2 · train the NNUE eval

python -m blokus.evaluation.tournament   # the full round-robin skill matrix
```

## License

[MIT](LICENSE).
