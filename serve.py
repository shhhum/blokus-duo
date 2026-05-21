"""Local inference server for *Play Blokus Duo — Human vs AI*.

This serves the single-page UI (``play_human_vs_ai.html``) and exposes a tiny
JSON API that lets the browser play against the *actual trained checkpoints*
in ``runs/`` (Phase A · REINFORCE), ``runs_ppo/`` (Phase B · PPO) and
``runs_az/`` (Phase C · AlphaZero), plus the heuristic ``random`` / ``greedy``
opponents.

The server is deliberately dependency-free (Python stdlib only) and reuses the
*exact* training code paths — ``env_blokus_duo``, ``encoding``, ``nets``,
``agent_reinforce``, ``algos.mcts`` and the ``agents/`` bots — so a model plays
here precisely as it was trained.  The browser never has to re-implement the
11-plane encoding: it posts the raw board state, the server reconstructs an
env, runs the selected model, and returns the resolved move in board
coordinates.

Run it with the prepared venv (numpy<2 so torch 2.0.1 is happy)::

    .venv-server/bin/python serve.py            # opens the browser for you

Endpoints
---------
GET  /                 -> the game UI
GET  /api/models       -> curated list of selectable opponents
POST /api/ai-move      -> { board, remaining, turn, step_count, model_id, sims? }
                          -> { move:{pid,oid,x,y,cells}, value?, top?, ... }
GET  /api/health       -> { ok: true }
"""

from __future__ import annotations

import glob
import json
import os
import sys
import threading
import time
import traceback
import warnings
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

HTML_FILE = os.path.join(ROOT, "play_human_vs_ai.html")
HOST = os.environ.get("BLOKUS_HOST", "127.0.0.1")
PORT = int(os.environ.get("BLOKUS_PORT", "8000"))

# Heavy imports are done lazily inside the worker so ``/api/models`` and the
# page load stay instant even on a cold start.
_TORCH = None
_ENV_MOD = None
_LOCK = threading.Lock()


def _lazy_imports():
    global _TORCH, _ENV_MOD
    if _TORCH is None:
        import torch  # noqa: WPS433

        import env_blokus_duo as env_mod  # noqa: WPS433

        torch.set_num_threads(max(1, (os.cpu_count() or 4)))
        _TORCH = torch
        _ENV_MOD = env_mod
    return _TORCH, _ENV_MOD


# --------------------------------------------------------------------------- #
#  Model discovery + curation
# --------------------------------------------------------------------------- #
#
# A *registry entry* describes one selectable opponent shown in the UI.  Trained
# nets are loaded lazily and cached on first use.

PIECE_SIZES = [1, 2, 3, 3, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5]


def _read_args(run_dir: str) -> dict:
    p = os.path.join(run_dir, "args.json")
    try:
        with open(p) as fh:
            return json.load(fh)
    except Exception:
        return {}


def _discover() -> list:
    """Return a curated, difficulty-ordered list of opponent registry entries.

    Heuristic opponents are always present.  For each trained run we surface the
    *headline* checkpoint (``best_final`` > ``policy_final``) plus, where useful,
    one or two milestone checkpoints so there is a real difficulty ladder.
    """
    entries: list = []

    entries.append({
        "id": "heuristic:random",
        "label": "Random",
        "group": "Warm-up",
        "tagline": "Plays any legal move at random. A gentle start.",
        "tier": 1,
        "speed": "instant",
        "kind": "random",
    })
    entries.append({
        "id": "heuristic:greedy",
        "label": "Greedy",
        "group": "Warm-up",
        "tagline": "Always grabs the biggest piece it can. Surprisingly tough.",
        "tier": 2,
        "speed": "instant",
        "kind": "greedy",
    })

    # Phase D · Search -- classical alpha-beta. One engine; three difficulty
    # levels produced purely by config (depth / eval / move-selection), so the
    # ladder is stable and tunable with no training involved.
    entries.append({
        "id": "search:apprentice",
        "label": "Search · Apprentice",
        "group": "Phase D · Search",
        "tagline": "Two-ply alpha-beta. Thinks ahead, but not far — and not always sharply.",
        "tier": 3,
        "speed": "fast",
        "kind": "search",
        "preset": "apprentice",
    })
    entries.append({
        "id": "search:strategist",
        "label": "Search · Strategist",
        "group": "Phase D · Search",
        "tagline": "Three-ply search with full positional eval. Consistent and genuinely tough.",
        "tier": 4,
        "speed": "fast",
        "kind": "search",
        "preset": "strategist",
    })
    entries.append({
        "id": "search:grandmaster",
        "label": "Search · Grandmaster",
        "group": "Phase D · Search",
        "tagline": "Iterative-deepening search that plays the endgame out exactly. The strongest.",
        "tier": 5,
        "speed": "slow",
        "kind": "search",
        "preset": "grandmaster",
    })

    # Phase A · REINFORCE -- the episode count is the real signal of strength;
    # infer it from the checkpoint filenames (old runs have no args.json) and
    # only surface runs that trained long enough to matter.
    a_entries = []
    for mdir in sorted(glob.glob(os.path.join(ROOT, "runs", "*", "models"))):
        run_dir = os.path.dirname(mdir)
        run = os.path.basename(run_dir)
        args = _read_args(run_dir)
        if not args:
            # Pre-2026 runs predate the Phase A bugfix and use the legacy 8-D
            # move features, incompatible with the current 7-D PolicyNet.
            continue
        eps = args.get("episodes", 0)
        for cand in glob.glob(os.path.join(mdir, "policy_ep*.pt")):
            try:
                eps = max(eps, int(os.path.basename(cand)[len("policy_ep"):-3]))
            except ValueError:
                pass
        final = os.path.join(mdir, "policy_final.pt")
        if not os.path.exists(final):
            cands = sorted(glob.glob(os.path.join(mdir, "policy_ep*.pt")))
            if not cands:
                continue
            final = cands[-1]
        if eps < 500:  # skip the throw-away smoke runs
            continue
        a_entries.append((eps, run, final))
    a_entries.sort(reverse=True)
    for eps, run, path in a_entries[:2]:  # at most the two best A runs
        tier = 3 if eps >= 4000 else (2 if eps >= 1500 else 1)
        entries.append({
            "id": f"phaseA:{run}:{os.path.basename(path)}",
            "label": f"REINFORCE · {eps:,} ep",
            "group": "Phase A · REINFORCE",
            "tagline": "The original tiny policy net. Light on its feet, shallow plans.",
            "tier": tier,
            "speed": "instant",
            "kind": "phaseA",
            "path": path,
        })

    # Phase B · PPO -- final + a couple of milestones from the long run.
    for mdir in sorted(glob.glob(os.path.join(ROOT, "runs_ppo", "*", "models"))):
        run_dir = os.path.dirname(mdir)
        run = os.path.basename(run_dir)
        iters = _read_args(run_dir).get("iterations", 0)
        picks = []
        final = os.path.join(mdir, "policy_final.pt")
        if os.path.exists(final):
            picks.append(("final", final))
        if iters and iters >= 40:
            for it in (40, 80):
                cand = os.path.join(mdir, f"policy_it{it}.pt")
                if os.path.exists(cand):
                    picks.append((f"it{it}", cand))
        for tag, path in picks:
            strong = iters and iters >= 40
            entries.append({
                "id": f"phaseB:{run}:{os.path.basename(path)}",
                "label": f"PPO self-play{'' if tag == 'final' else ' · ' + tag}",
                "group": "Phase B · PPO",
                "tagline": "Self-play PPO against a snapshot pool."
                           + (" Long run." if strong else " Short run."),
                "tier": 4 if (strong and tag == "final") else 3,
                "speed": "fast",
                "kind": "phaseB",
                "path": path,
            })

    # Phase C · AlphaZero -- headline best_final, raw + MCTS deep-search.
    for mdir in sorted(glob.glob(os.path.join(ROOT, "runs_az", "*", "models"))):
        run_dir = os.path.dirname(mdir)
        run = os.path.basename(run_dir)
        args = _read_args(run_dir)
        iters = args.get("iterations", 0)
        strong = bool(iters and iters >= 20)
        head = None
        for name in ("best_final.pt", "policy_final.pt"):
            cand = os.path.join(mdir, name)
            if os.path.exists(cand):
                head = (name, cand)
                break
        if head is None:
            continue
        name, path = head
        base = f"phaseC:{run}:{name}"
        entries.append({
            "id": base + ":raw",
            "label": "AlphaZero ⚡ policy" + ("" if strong else " (short)"),
            "group": "Phase C · AlphaZero",
            "tagline": "The AZ net's instinct — one forward pass, no search.",
            "tier": 4 if strong else 3,
            "speed": "fast",
            "kind": "phaseC_raw",
            "path": path,
        })
        entries.append({
            "id": base + ":mcts",
            "label": "AlphaZero 🧠 deep search" + ("" if strong else " (short)"),
            "group": "Phase C · AlphaZero",
            "tagline": "Full MCTS at inference. The strongest — and the slowest.",
            "tier": 5 if strong else 4,
            "speed": "slow",
            "kind": "phaseC_mcts",
            "path": path,
            "supportsSims": True,
            "defaultSims": 64,
        })

    return entries


_REGISTRY = {e["id"]: e for e in _discover()}
_BOT_CACHE: dict = {}


def _try_load_pv(path: str):
    """Load a ``PolicyValueNet`` checkpoint, probing common width/depth combos.

    args.json is trusted first; if that fails we brute-force the handful of
    configs actually used across the runs so a mislabelled run still loads.
    """
    torch, _ = _lazy_imports()
    from nets import NetConfig, PolicyValueNet

    state = torch.load(path, map_location="cpu")
    state = state["policy_state"] if isinstance(state, dict) and "policy_state" in state else state

    run_dir = os.path.dirname(os.path.dirname(path))
    args = _read_args(run_dir)
    combos = []
    if args.get("n_blocks") and args.get("channels"):
        combos.append((args["n_blocks"], args["channels"]))
    for c in [(6, 64), (5, 64), (3, 32), (4, 64), (8, 96)]:
        if c not in combos:
            combos.append(c)

    last_err = None
    for nb, ch in combos:
        try:
            net = PolicyValueNet(NetConfig(n_blocks=nb, channels=ch))
            net.load_state_dict(state)
            net.eval()
            return net
        except Exception as exc:  # noqa: PERF203
            last_err = exc
    raise RuntimeError(f"could not load {path}: {last_err}")


def _build_bot(entry: dict):
    """Instantiate (and cache) the bot/net for a registry entry."""
    torch, _ = _lazy_imports()
    kind = entry["kind"]

    if kind == "random":
        from agents.random_bot import RandomBot
        return ("bot", RandomBot(seed=int(time.time()) % 100000))
    if kind == "greedy":
        from agents.greedy_bot import GreedyLargestBot
        return ("bot", GreedyLargestBot(seed=int(time.time()) % 100000))

    if kind == "search":
        from agents.alphabeta_bot import AlphaBetaBot
        return ("bot", AlphaBetaBot.from_preset(entry["preset"],
                                                seed=int(time.time()) % 100000))

    if kind == "phaseA":
        from agent_reinforce import PolicyNet
        from agents.policy_bot import PolicyBot
        net = PolicyNet()
        state = torch.load(entry["path"], map_location="cpu")
        state = state["policy_state"] if isinstance(state, dict) and "policy_state" in state else state
        net.load_state_dict(state)
        net.eval()
        return ("bot", PolicyBot(net, device="cpu", temperature=0.0))

    if kind in ("phaseB", "phaseC_raw"):
        from agents.pv_bot import PVBot
        net = _try_load_pv(entry["path"])
        return ("pv", PVBot(net, device="cpu", temperature=0.0), net)

    if kind == "phaseC_mcts":
        net = _try_load_pv(entry["path"])
        return ("mcts", net)

    raise ValueError(f"unknown kind {kind}")


def _get_bot(model_id: str):
    with _LOCK:
        if model_id not in _REGISTRY:
            raise KeyError(model_id)
        if model_id not in _BOT_CACHE:
            _BOT_CACHE[model_id] = _build_bot(_REGISTRY[model_id])
        return _BOT_CACHE[model_id]


# --------------------------------------------------------------------------- #
#  Env reconstruction + move selection
# --------------------------------------------------------------------------- #

def _make_env(state: dict):
    _, env_mod = _lazy_imports()
    env = env_mod.BlokusDuoEnv()
    board = state["board"]
    size = env.size
    env.board = [[int(board[y][x]) for x in range(size)] for y in range(size)]
    rem = state["remaining"]
    env.remaining = {
        0: set(int(p) for p in rem.get("0", rem.get(0, []))),
        1: set(int(p) for p in rem.get("1", rem.get(1, []))),
    }
    env.turn = int(state.get("turn", 0))
    env.step_count = int(state.get("step_count", 0))
    s0 = sum(1 for row in env.board for v in row if v == 1)
    s1 = sum(1 for row in env.board for v in row if v == 2)
    env.scores = [s0, s1]
    pl = state.get("passed_last", [False, False])
    env.passed_last = [bool(pl[0]), bool(pl[1])]
    return env


def _pv_value_and_top(net, env, player, legal, chosen_idx):
    """Return (value in -1..1 from `player` POV, top-3 [{label,prob}]) for a PV net."""
    torch, _ = _lazy_imports()
    import torch.nn.functional as F  # noqa: WPS433

    from encoding import moves_to_tensors, state_to_planes

    planes = state_to_planes(env, player)
    piece_ids, orient_ids, cell_flat, cell_count = moves_to_tensors(env, legal)
    planes_t = torch.from_numpy(planes).unsqueeze(0)
    legal_mask = torch.ones((1, len(legal)), dtype=torch.bool)
    with torch.no_grad():
        logits, value = net(
            planes_t,
            torch.from_numpy(piece_ids).unsqueeze(0),
            torch.from_numpy(orient_ids).unsqueeze(0),
            torch.from_numpy(cell_flat).unsqueeze(0),
            torch.from_numpy(cell_count).unsqueeze(0),
            legal_mask,
        )
        probs = F.softmax(logits, dim=-1).squeeze(0)
    order = torch.argsort(probs, descending=True)[:3].tolist()
    from env_blokus_duo import BlokusDuoEnv
    lib = BlokusDuoEnv().piece_library
    names = ["Mono", "Domino", "L3", "I3", "I4", "O4", "L4", "T4", "S4", "F",
             "I5", "L5", "P", "N", "T5", "U", "V", "W", "X", "Y", "Z"]
    top = []
    for i in order:
        pid = legal[i][0]
        top.append({"label": names[pid] if pid < len(names) else str(pid),
                    "prob": round(float(probs[i]), 4)})
    return round(float(value.item()), 4), top


def _choose_move(state: dict):
    """Core: reconstruct env, run the selected opponent, return resolved move."""
    model_id = state["model_id"]
    entry = _REGISTRY[model_id]
    env = _make_env(state)
    player = env.turn

    legal = env.legal_moves(player)
    t0 = time.time()
    if not legal:
        return {"move": None, "pass": True, "legal_count": 0,
                "elapsed_ms": 0, "model": entry["label"]}

    loaded = _get_bot(model_id)
    value = None
    top = None

    if loaded[0] == "bot":
        mv = loaded[1].choose(env, player, legal)
    elif loaded[0] == "pv":
        _, bot, net = loaded
        mv = bot.choose(env, player, legal)
        try:
            idx = legal.index(mv)
        except ValueError:
            idx = 0
        try:
            value, top = _pv_value_and_top(net, env, player, legal, idx)
        except Exception:
            value, top = None, None
    elif loaded[0] == "mcts":
        net = loaded[1]
        from algos.mcts import MCTS
        import numpy as np  # noqa: WPS433
        sims = int(state.get("sims", entry.get("defaultSims", 64)))
        sims = max(8, min(400, sims))
        mcts = MCTS(net, device="cpu", sims=sims, add_dirichlet_at_root=False)
        root = mcts.run(env, player)
        if root.N is None or len(root.N) == 0:
            mv = legal[0]
        else:
            idx = int(np.argmax(root.N))
            mv = root.legal_moves[idx]
            visits = int(root.N.sum())
            value = round(float(root.Q[idx]), 4) if root.Q is not None else None
            top = [{"label": f"{visits} sims", "prob": round(float(root.N[idx]) / max(1, visits), 4)}]
    else:
        mv = legal[0]

    pid, oid, x, y, cells = mv
    elapsed = int((time.time() - t0) * 1000)
    return {
        "move": {"pid": int(pid), "oid": int(oid), "x": int(x), "y": int(y),
                 "cells": [[int(cx), int(cy)] for cx, cy in cells]},
        "legal_count": len(legal),
        "elapsed_ms": elapsed,
        "value": value,
        "top": top,
        "model": entry["label"],
    }


# --------------------------------------------------------------------------- #
#  HTTP plumbing
# --------------------------------------------------------------------------- #

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # quieter console
        if "/api/ai-move" in (args[0] if args else ""):
            sys.stderr.write("  · move request\n")

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self._send(204, b"")

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html", "/play_human_vs_ai.html"):
            try:
                with open(HTML_FILE, "rb") as fh:
                    self._send(200, fh.read(), "text/html; charset=utf-8")
            except Exception as exc:
                self._send(500, {"error": str(exc)})
            return
        if path == "/api/health":
            self._send(200, {"ok": True})
            return
        if path == "/api/models":
            self._send(200, {"models": list(_REGISTRY.values())})
            return
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path.split("?")[0] != "/api/ai-move":
            self._send(404, {"error": "not found"})
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            state = json.loads(self.rfile.read(n) or b"{}")
            if state.get("model_id") not in _REGISTRY:
                self._send(400, {"error": f"unknown model_id {state.get('model_id')!r}"})
                return
            result = _choose_move(state)
            self._send(200, result)
        except Exception as exc:
            traceback.print_exc()
            self._send(500, {"error": str(exc), "trace": traceback.format_exc()})


def main():
    n_models = len(_REGISTRY)
    url = f"http://{HOST}:{PORT}/"
    bar = "═" * 56
    print(f"\n  ╔{bar}╗")
    print("  ║  Blokus Duo · Human vs Trained AI" + " " * 22 + "║")
    print(f"  ╠{bar}╣")
    print(f"  ║  ▸ Open:   {url}".ljust(58) + "║")
    print(f"  ║  ▸ Models: {n_models} opponents discovered".ljust(58) + "║")
    print("  ║  ▸ Stop:   Ctrl+C".ljust(58) + "║")
    print(f"  ╚{bar}╝\n")

    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    if os.environ.get("BLOKUS_NO_OPEN") != "1":
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n  Bye! 👋\n")
        httpd.shutdown()


if __name__ == "__main__":
    main()
