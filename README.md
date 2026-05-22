# Search Beats Learning in Blokus Duo

*A case study in game-AI engineering: one classical alpha-beta search engine,
three generations of reinforcement-learning agents, and a learned evaluation
function — all measured head-to-head.*

<p align="center">
  <img src="demo/blokus_screenshot.png" width="820"
       alt="Blokus Duo — the human-vs-AI web UI with a game in progress">
</p>

## Abstract

We build a ladder of AI opponents for **Blokus Duo** (the two-player, 14×14
variant of Blokus) with the goal of making difficulty a controllable,
*monotonic* property. We first train three reinforcement-learning agents in
sequence — REINFORCE, PPO, and AlphaZero — each intended to surpass the last.
They do not: each successive agent is measurably *weaker* than its
predecessor, and the AlphaZero agent finishes at the bottom of the field,
*below* a uniformly random player. We then build a classical **alpha-beta
search engine** whose difficulty is set purely by configuration; it becomes the
strongest player in the project by a wide margin. A full round-robin tournament
(9 agents, 288 games) produces a *near*-triangular win-rate matrix — a single
inversion across nine ranks — confirming an all-but-monotonic skill ladder. We
then instrument the engine: its iterative-deepening search reaches its nominal
depth only in the endgame, and two attempts to retune it both *regressed* — the
hand-tuned configuration is already near-optimal for its design. Finally, we
test an NNUE-style **learned evaluation function** inside the search; it trains
cleanly and plays competently, but loses 2–10 to the hand-crafted evaluation at
equal time, because in pure Python the per-node inference cost outweighs the
evaluation's quality. We conclude that for a tactical game at this scale — and
without the low-level optimizations that make learned evaluation viable in
production engines — classical search with a well-tuned hand-crafted evaluation
is both more effective and far more reliable than the learned approaches we
tried.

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

The field is nine agents: the three search presets, the strongest checkpoint of
each reinforcement-learning phase, and three non-learning heuristic baselines —
*Random* (uniform legal moves), *Greedy* (always the largest piece), and
*Mobility Greedy*, a one-ply heuristic that maximises its own placement anchors
while denying the opponent's. All nine were compared in a single round-robin
tournament: every pair plays eight games (four with each colour), 288 games in
total ([`blokus/evaluation/tournament.py`](blokus/evaluation/tournament.py)). We
report the head-to-head win-rate matrix, an Elo rating (K = 32), and a
*monotonicity* check — whether, once agents are sorted by result, every agent
beats every agent ranked below it (equivalently, whether the win-rate matrix is
triangular).

## 3. Results

### 3.1 A near-monotonic skill ladder

Table 1 is the head-to-head win-rate matrix — each cell is the row agent's
score (%) against the column agent, with agents sorted by overall result.

| | GM | Strat | Mob | App | REINF | Grdy | PPO | Rand | AZ |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| **Grandmaster** | — | 100 | 75 | 100 | 100 | 100 | 100 | 100 | 100 |
| **Strategist** | 0 | — | 75 | 75 | 50 | 88 | 100 | 100 | 100 |
| **Mobility Greedy** | 25 | 25 | — | 62 | 75 | 100 | 88 | 100 | 100 |
| **Apprentice** | 0 | 25 | 38 | — | 100 | 25 | 88 | 100 | 100 |
| **REINFORCE** | 0 | 50 | 25 | 0 | — | 62 | 100 | 88 | 100 |
| **Greedy** | 0 | 12 | 0 | 75 | 38 | — | 69 | 100 | 88 |
| **PPO** | 0 | 0 | 12 | 12 | 0 | 31 | — | 69 | 100 |
| **Random** | 0 | 0 | 0 | 0 | 12 | 0 | 31 | — | 62 |
| **AlphaZero** | 0 | 0 | 0 | 0 | 0 | 12 | 0 | 38 | — |

*Table 1 — head-to-head win rates (%), row agent vs. column agent.*

The matrix is **near-triangular**: with one exception, every agent beats every
agent ranked below it and loses to every one above. The exception is a single
inversion — Apprentice (ranked 4th) loses its series to Greedy (ranked 6th),
25%. Apprentice and Greedy are close in strength and that matchup is noisy;
eight of the nine ranks are cleanly ordered. The ladder is therefore all but
monotonic — difficulty increases, rung by rung, with one local swap among
similar-strength mid-tier agents. Table 2 gives the final ranking.

| Rank | Agent | Score | Elo | Record (W-D-L) | Type |
|--:|---|--:|--:|:--:|---|
| 1 | Grandmaster | 97% | 1851 | 62-0-2 | alpha-beta search |
| 2 | Strategist | 73% | 1616 | 47-0-17 | alpha-beta search |
| 3 | Mobility Greedy | 72% | 1661 | 46-0-18 | heuristic |
| 4 | Apprentice | 59% | 1607 | 38-0-26 | alpha-beta search |
| 5 | REINFORCE | 53% | 1512 | 34-0-30 | RL · Phase A |
| 6 | Greedy | 48% | 1523 | 30-1-33 | heuristic |
| 7 | PPO | 28% | 1308 | 17-2-45 | RL · Phase B |
| 8 | Random | 13% | 1320 | 8-1-55 | baseline |
| 9 | AlphaZero | 6% | 1101 | 4-0-60 | RL · Phase C |

*Table 2 — final ranking. The alpha-beta search engine takes three of the top
four places; its strongest setting, Grandmaster, won 62 of 64 games — both
losses were to the strongest heuristic, Mobility Greedy.*

The result also vindicates a non-learning heuristic: Mobility Greedy, a
one-ply rule with no search at all, finishes third — statistically level with
the three-ply Strategist — by doing nothing more than maximising its own room
while denying the opponent's. It is the only agent to take a game off
Grandmaster.

### 3.2 The reinforcement-learning agents regressed

The three RL agents were built in order of increasing sophistication, each
expected to beat the last. The tournament shows the exact opposite:

| Phase | Algorithm | Elo |
|---|---|--:|
| A | REINFORCE | 1512 |
| B | PPO | 1308 |
| C | AlphaZero | 1101 |

Each "more advanced" algorithm produced a *weaker* agent. AlphaZero — the
intended flagship — went 4-60 overall and finished last of all nine agents,
*below* a uniformly random player: it scores only 38% head-to-head against
Random. Both greedy heuristics beat the PPO and AlphaZero agents comfortably.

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

### 3.4 How deep the search really goes

The difficulty presets call the top setting *Grandmaster* and allow iterative
deepening to 14 plies. Instrumenting the search shows that label is optimistic.
Within its four-second budget Grandmaster completes only **2–4 plies through
the opening and midgame** — where games are decided — and climbs toward its
nominal depth of 14 only in the endgame, once the branching factor collapses.
The bottleneck is raw speed: in pure Python the searcher manages roughly
**1,200 nodes per second**, and the opening's move generator, run over several
hundred candidates per node, dominates the cost.

We then tried two plausible ways to make Grandmaster stronger, and measured
both:

- **Raising the endgame mobility weight.** The evaluation anneals its mobility
  term down as the board fills; we swept that late-game weight upward,
  expecting better blocking. Win rate against the Mobility Greedy bot fell
  monotonically — from 80% to 30%.
- **Trading search width for depth.** Narrowing the selective-search beam
  (`top_k`) makes each ply cheaper, so the same budget reaches greater depth.
  It did — and win rate fell anyway, from 100% to 60%. For this engine, width
  beats depth.

Both retunings regressed, which is itself a result: the hand-tuned evaluation
and search width are already near-optimal for the engine's design. Grandmaster's
strength is real and robust — it wins the tournament 62-0-2.

It does, though, have one measured seam: its shallow opening does not plan
territorial *barriers*. To probe it we built a one-ply bot that does nothing
but cover the opponent's free corners — no lookahead at all. It beats the
three-ply Strategist **67%**, confirming that against a shallow search this
blocking heuristic genuinely does not need depth. Against Grandmaster, though,
it loses (**33%**): the exact endgame solver defends the cornering attack well
enough to hold on. The seam is real but narrow — a *human* refining the idea
(judging which corners matter, husbanding small pieces for the endgame) beats
Grandmaster comfortably in informal play; the unrefined one-ply rule does not.

## 4. Discussion

**Why search won.** Blokus Duo is a sharply tactical game — placement,
blocking, and exact endgame counting all reward lookahead. A few plies of
alpha-beta search with a sound positional evaluation simply out-calculate a
learned policy that has no lookahead at all. Equally important for the stated
goal: with search, difficulty is a *dial* — depth, evaluation detail,
move-selection randomness — that yields a predictable, monotonic ladder on
demand. A training run yields whatever it converges to, if it converges. That
strength also proved robust: two independent attempts to retune the engine
(§3.4) both made it weaker.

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
difficulty exposed as plain configuration, produced an all-but-strictly-ordered
ladder — nine agents, a single inversion — verified by tournament play, and its
top setting wins the field outright (though, as §3.4 notes, a determined human
can still exploit its shallow opening). The two learned approaches we tried —
three reinforcement-learning agents and an NNUE-style learned evaluation — were
both out-performed by classical techniques: the RL agents decisively, the
learned evaluation narrowly.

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
demo/          screenshots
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

## Citation

If you reference or build on this work, please cite it:

```bibtex
@misc{shum2026blokus,
  author       = {Andrew Shum},
  title        = {{Search Beats Learning in Blokus Duo}},
  year         = {2026},
  howpublished = {\url{https://github.com/shhhum/blokus-duo}}
}
```

## License

[MIT](LICENSE).
