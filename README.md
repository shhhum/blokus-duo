Blokus Duo RL 14x14 — includes env_blokus_duo.py, agent_reinforce.py, train.py, sample_game_14x14.json, and HTML viewers.

## Play against your trained AI

A polished browser game where you play Blokus Duo against the **actual trained
checkpoints** (Phase A · REINFORCE, Phase B · PPO, Phase C · AlphaZero) plus the
heuristic `random` / `greedy` opponents.

```bash
./play.sh
```

That builds an isolated `.venv-server` (reuses the system torch, pins
`numpy<2` so torch 2.0.1's numpy bridge works), starts a tiny local inference
server (`serve.py`), and opens the game in your browser at
<http://127.0.0.1:8000/>.

- **`serve.py`** — stdlib-only HTTP server. It reuses the *exact* training code
  (`env_blokus_duo`, `encoding`, `nets`, `algos.mcts`, `agents/`), so every
  model plays precisely as it was trained. The browser posts the board state;
  the server reconstructs an env, runs the chosen model, and returns the move.
- **`play_human_vs_ai.html`** — the UI: live ghost preview, legal-landing-spot
  highlights, animated turn/score, an opponent picker grouped by training
  phase with a search-depth control for AlphaZero MCTS, and a game-over recap.

Pick the opponent from the **⚔️ Opponent** panel. AlphaZero offers a fast
"⚡ policy" mode (one forward pass) and a "🧠 deep search" mode (full MCTS at
inference — strongest, but the opening move can take ~15-25s at high depth).
