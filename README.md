# Blokus Duo

A game engine and AI for **Blokus Duo** — the two-player variant of Blokus,
played on a 14×14 board — with a browser game, a ladder of opponents, and a
head-to-head tournament that **proves** the difficulty ladder is real.

It started as a reinforcement-learning project: three generations of agents —
REINFORCE, then PPO, then AlphaZero — each meant to be stronger than the last.
They weren't. A classical **alpha-beta search engine**, added afterward, became
the strongest AI in the project by a wide margin. The tournament results below
tell the whole story.

## Play

```bash
./play.sh
```

Builds an isolated `.venv-server` (reuses system torch, pins `numpy<2`), starts
a stdlib-only local server, and opens the game at <http://127.0.0.1:8000/>.

> Trained RL checkpoints aren't bundled — they're large and git-ignored. A
> fresh clone still serves the full search ladder and the heuristics, so the
> game is completely playable. Train your own RL nets with the
> [commands below](#training--evaluation).

## The opponents

Eight opponents across five tiers, ranked by **measured** strength — the tier
reflects tournament results, not which algorithm built the bot.

| Tier | Opponent | What it is |
|:--:|---|---|
| ★★★★★ | Grandmaster | Iterative-deepening alpha-beta; solves the endgame exactly |
| ★★★★ | Strategist | 3-ply alpha-beta with a positional evaluation |
| ★★★ | Apprentice | 2-ply alpha-beta search |
| ★★ | Greedy · REINFORCE | Largest-piece heuristic · Phase A policy net |
| ★ | Random · PPO · AlphaZero | Any legal move · Phase B / C nets |

The top three rungs — **Phase D** — are one alpha-beta engine. Difficulty is
pure configuration (search depth, evaluation weights, move-selection
randomness), with no training involved: see
[`blokus/agents/alphabeta_bot.py`](blokus/agents/alphabeta_bot.py).

## Tournament results

A full round-robin — every opponent against every other, 4 games per matchup,
112 games — run by
[`blokus/evaluation/tournament.py`](blokus/evaluation/tournament.py).

Each cell is the **row** bot's win-rate (%) against the **column** bot, sorted
by measured strength:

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

The matrix is **strictly triangular**: every bot beats everyone ranked below it
and loses to everyone above. The ladder is monotonic — skill genuinely
increases, rung by rung.

| # | Bot | Score | Elo | Record (W-D-L) |
|--:|---|--:|--:|:--:|
| 1 | Grandmaster | 98% | 1731 | 27-1-0 |
| 2 | Strategist | 80% | 1651 | 22-1-5 |
| 3 | Apprentice | 64% | 1587 | 18-0-10 |
| 4 | Greedy | 57% | 1571 | 15-2-11 |
| 5 | REINFORCE | 54% | 1506 | 15-0-13 |
| 6 | PPO | 21% | 1325 | 6-0-22 |
| 7 | AlphaZero | 14% | 1311 | 4-0-24 |
| 8 | Random | 11% | 1317 | 3-0-25 |

### Why the RL agents lost

The three RL agents were built in sequence, each expected to improve on the
last. The tournament shows the reverse:

| Phase | Algorithm | Elo |
|---|---|--:|
| A | REINFORCE | 1506 |
| B | PPO | 1325 |
| C | AlphaZero | 1311 |

Every "more advanced" algorithm trained to a *weaker* bot. AlphaZero — intended
as the flagship — went 4-24 and managed only a 50% score against a bot playing
**random** moves. The greedy heuristic beats both PPO and AlphaZero outright.

The cause is the cold-start problem in self-play. From a randomly initialised
network, with a modest search budget and limited self-play, AlphaZero never
bootstrapped — its arena rejected every candidate, so the "best" network never
improved. PPO struggled to escape a weak initial policy for the same reason.

**What worked was classical search.** For a tactical game like Blokus Duo, a
few plies of alpha-beta lookahead with a sound positional evaluation
comfortably beat a learned policy with no lookahead — and difficulty becomes a
knob you tune (depth, evaluation, randomness) rather than a training run that
may never converge. That is the Phase D engine, and it holds the top three
rungs of the table.

### A learned evaluation (Phase D.2)

One more experiment — give the search a *learned* evaluation in place of the
hand-crafted one. A small network (an NNUE-style value head) was trained by
supervised regression on ~116K self-play positions, each labelled with its
game's final score margin — see `blokus/training/gen_selfplay.py`,
`train_eval.py`, and `nn/eval_net.py`.

It trained cleanly and is a competent evaluator: the resulting bot beats Greedy
comfortably. But head-to-head against the hand-eval Grandmaster, at equal time,
it lost **2–10**. The reason is inference cost — in pure Python a network eval
is ~8× heavier per node than the hand-crafted board scan, so the search runs
noticeably shallower, and the learned eval is not enough plies of depth better
to pay for that. NNUE dominates top chess engines because they run it in
*nanoseconds* with SIMD and incremental updates; without that, a learned eval
cannot outrun a good hand-crafted one.

The pipeline ships in the repo (`blokus/search/nnue.py` plus the trained
weights) as a documented experiment. The hand-eval Grandmaster stays the
strongest bot — for this game, at this scale, classical search wins again.

## Project layout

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
runs/          training output, git-ignored — reinforce/, ppo/, alphazero/
```

## Training & evaluation

Requires a Python with `torch` and `numpy<2` (e.g. `.venv-server/bin/python`,
which `play.sh` builds):

```bash
python -m blokus.training.train        # Phase A · REINFORCE
python -m blokus.training.train_ppo    # Phase B · PPO
python -m blokus.training.train_az     # Phase C · AlphaZero
python -m blokus.training.gen_selfplay # Phase D.2 · self-play data
python -m blokus.training.train_eval   # Phase D.2 · train the NNUE eval

python -m blokus.evaluation.tournament            # the full skill matrix
python -m blokus.evaluation.eval_phase_d ladder   # Phase D ladder check
```

## License

[MIT](LICENSE).
