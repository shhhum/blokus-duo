"""Opponent catalog — the curated, honestly-tiered list of selectable bots.

The difficulty ``tier`` (1-5) reflects *measured* strength from a full
round-robin tournament (see :mod:`blokus.evaluation.tournament`), not which
algorithm produced a bot. By head-to-head Elo:

* tier 5 — Grandmaster (~1850)
* tier 4 — Mobility Greedy (~1660), Strategist (~1620)
* tier 3 — Apprentice (~1610)
* tier 2 — Greedy (~1520), REINFORCE (~1510)
* tier 1 — PPO (~1310), Random (~1320), AlphaZero (~1100)

Each successive RL phase trained to a *weaker* bot, so AlphaZero (Phase C)
sits at the bottom of the field — below Random — while the alpha-beta search
ladder holds the top.

Only the strongest checkpoint of each RL phase is surfaced. Each entry is a
plain dict: the browser UI renders it and the server dispatches on ``kind``.
``build_catalog`` returns heuristics, then the search ladder, then the RL nets.
"""

from __future__ import annotations

import glob
import os
from typing import List, Optional


def read_args(run_dir: str) -> dict:
    """Best-effort read of a training run's ``args.json`` (older runs lack it)."""
    import json

    try:
        with open(os.path.join(run_dir, "args.json")) as fh:
            return json.load(fh)
    except Exception:
        return {}


# --------------------------------------------------------------------------- #
#  Static opponents — heuristics and the Phase D search ladder
# --------------------------------------------------------------------------- #
_HEURISTICS: List[dict] = [
    {
        "id": "heuristic:random",
        "label": "Random",
        "group": "Heuristic",
        "tagline": "Plays any legal move at random. A gentle start.",
        "tier": 1,
        "speed": "instant",
        "kind": "random",
    },
    {
        "id": "heuristic:greedy",
        "label": "Greedy",
        "group": "Heuristic",
        "tagline": "Always grabs the biggest piece it can. Surprisingly tough.",
        "tier": 2,
        "speed": "instant",
        "kind": "greedy",
    },
    {
        "id": "heuristic:mobility",
        "label": "Mobility Greedy",
        "group": "Heuristic",
        "tagline": "Greedy, but plays for space — grabs the biggest piece "
                   "while maximising its own room and denying yours.",
        "tier": 4,
        "speed": "instant",
        "kind": "mobility",
    },
]

_SEARCH_LADDER: List[dict] = [
    {
        "id": "search:apprentice",
        "label": "Apprentice",
        "group": "Search engine",
        "tagline": "Two-ply alpha-beta. Thinks ahead, but not far.",
        "tier": 3,
        "speed": "fast",
        "kind": "search",
        "preset": "apprentice",
    },
    {
        "id": "search:strategist",
        "label": "Strategist",
        "group": "Search engine",
        "tagline": "Three-ply search with full positional eval. Genuinely tough.",
        "tier": 4,
        "speed": "fast",
        "kind": "search",
        "preset": "strategist",
    },
    {
        "id": "search:grandmaster",
        "label": "Grandmaster",
        "group": "Search engine",
        "tagline": "Iterative-deepening search that plays the endgame out exactly.",
        "tier": 5,
        "speed": "slow",
        "kind": "search",
        "preset": "grandmaster",
    },
]


# --------------------------------------------------------------------------- #
#  Discovered opponents — the strongest trained checkpoint of each RL phase
# --------------------------------------------------------------------------- #
def _phase_a(root: str) -> Optional[dict]:
    """Strongest REINFORCE checkpoint — most training episodes wins."""
    best = None  # (episodes, run_name, path)
    for mdir in sorted(glob.glob(os.path.join(root, "*", "models"))):
        run_dir = os.path.dirname(mdir)
        args = read_args(run_dir)
        if not args:
            continue  # pre-2026 runs use legacy 8-D features — incompatible
        eps = args.get("episodes", 0)
        for cand in glob.glob(os.path.join(mdir, "policy_ep*.pt")):
            try:
                eps = max(eps, int(os.path.basename(cand)[9:-3]))
            except ValueError:
                pass
        final = os.path.join(mdir, "policy_final.pt")
        if not os.path.exists(final):
            cands = sorted(glob.glob(os.path.join(mdir, "policy_ep*.pt")))
            if not cands:
                continue
            final = cands[-1]
        if eps >= 500 and (best is None or eps > best[0]):
            best = (eps, os.path.basename(run_dir), final)
    if best is None:
        return None
    eps, run, path = best
    return {
        "id": "phaseA:" + run,
        "label": "REINFORCE · {:,} ep".format(eps),
        "group": "Neural net (RL)",
        "tagline": "Phase A: a tiny policy net trained by REINFORCE. Roughly "
                   "Greedy's level, and plays on instinct with no lookahead.",
        "tier": 2,
        "speed": "instant",
        "kind": "phaseA",
        "path": path,
    }


def _phase_b(root: str) -> Optional[dict]:
    """Final checkpoint of the longest PPO run."""
    best = None  # (iterations, run_dir, path)
    for mdir in sorted(glob.glob(os.path.join(root, "*", "models"))):
        run_dir = os.path.dirname(mdir)
        final = os.path.join(mdir, "policy_final.pt")
        if not os.path.exists(final):
            continue
        iters = read_args(run_dir).get("iterations", 0)
        if best is None or iters > best[0]:
            best = (iters, run_dir, final)
    if best is None:
        return None
    _, run_dir, path = best
    return {
        "id": "phaseB:" + os.path.basename(run_dir),
        "label": "PPO self-play",
        "group": "Neural net (RL)",
        "tagline": "Phase B: a policy-value net trained by self-play PPO. "
                   "Self-play stalled — it plays down near Random's level.",
        "tier": 1,
        "speed": "fast",
        "kind": "phaseB",
        "path": path,
    }


def _phase_c(root: str) -> Optional[dict]:
    """Best checkpoint of the longest AlphaZero run, played with full MCTS."""
    best = None  # (iterations, run_dir, path)
    for mdir in sorted(glob.glob(os.path.join(root, "*", "models"))):
        run_dir = os.path.dirname(mdir)
        ckpt = None
        for name in ("best_final.pt", "policy_final.pt"):
            cand = os.path.join(mdir, name)
            if os.path.exists(cand):
                ckpt = cand
                break
        if ckpt is None:
            continue
        iters = read_args(run_dir).get("iterations", 0)
        if best is None or iters > best[0]:
            best = (iters, run_dir, ckpt)
    if best is None:
        return None
    _, run_dir, path = best
    return {
        "id": "phaseC:" + os.path.basename(run_dir),
        "label": "AlphaZero 🧠 deep search",
        "group": "Neural net (RL)",
        "tagline": "Phase C: an AlphaZero net with full MCTS at inference. "
                   "Cold-start self-play stalled — barely above Random.",
        "tier": 1,
        "speed": "slow",
        "kind": "phaseC_mcts",
        "path": path,
        "supportsSims": True,
        "defaultSims": 64,
    }


def build_catalog(repo_root: str) -> List[dict]:
    """The curated opponent list: heuristics, the search ladder, then RL nets.

    ``repo_root`` is the directory that contains ``runs/``.
    """
    runs = os.path.join(repo_root, "runs")
    entries: List[dict] = list(_HEURISTICS) + list(_SEARCH_LADDER)
    for discover, sub in ((_phase_a, "reinforce"), (_phase_b, "ppo"),
                          (_phase_c, "alphazero")):
        entry = discover(os.path.join(runs, sub))
        if entry is not None:
            entries.append(entry)
    return entries
