"""Local inference server for *Play Blokus Duo — Human vs AI*.

Serves the single-page UI (``web/play_human_vs_ai.html``) and a tiny JSON API
so the browser can play against the Phase D search engine, the heuristics, and
the trained RL checkpoints under ``runs/``. The opponent list and its honest
difficulty tiers live in :mod:`blokus.server.catalog`.

Stdlib-only, and it reuses the exact game / encoding / model code from the
``blokus`` package, so a model plays here precisely as it was trained. The
browser posts the raw board state; the server reconstructs an env, runs the
selected opponent, and returns the resolved move in board coordinates.

Run it with the prepared venv (numpy<2 so torch 2.0.1 is happy)::

    .venv-server/bin/python -m blokus.server.serve

Endpoints
---------
GET  /                 -> the game UI
GET  /api/models       -> curated list of selectable opponents
POST /api/ai-move      -> { board, remaining, turn, step_count, model_id, sims? }
                          -> { move:{pid,oid,x,y,cells}, value?, top?, ... }
GET  /api/health       -> { ok: true }
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
import warnings
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from blokus.server.catalog import build_catalog, read_args

warnings.filterwarnings("ignore")

_HERE = os.path.dirname(os.path.abspath(__file__))      # blokus/server/
ROOT = os.path.dirname(os.path.dirname(_HERE))          # repo root — holds runs/

HTML_FILE = os.path.join(_HERE, "web", "play_human_vs_ai.html")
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

        import blokus.core.env_blokus_duo as env_mod  # noqa: WPS433

        torch.set_num_threads(max(1, (os.cpu_count() or 4)))
        _TORCH = torch
        _ENV_MOD = env_mod
    return _TORCH, _ENV_MOD


# --------------------------------------------------------------------------- #
#  Opponent registry
# --------------------------------------------------------------------------- #
#  Curation and honest difficulty tiers live in ``catalog.py``; trained nets
#  are loaded lazily and cached on first use.

_REGISTRY = {e["id"]: e for e in build_catalog(ROOT)}
_BOT_CACHE: dict = {}


def _try_load_pv(path: str):
    """Load a ``PolicyValueNet`` checkpoint, probing common width/depth combos.

    args.json is trusted first; if that fails we brute-force the handful of
    configs actually used across the runs so a mislabelled run still loads.
    """
    torch, _ = _lazy_imports()
    from blokus.nn.nets import NetConfig, PolicyValueNet

    state = torch.load(path, map_location="cpu")
    state = state["policy_state"] if isinstance(state, dict) and "policy_state" in state else state

    run_dir = os.path.dirname(os.path.dirname(path))
    args = read_args(run_dir)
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
        from blokus.agents.random_bot import RandomBot
        return ("bot", RandomBot(seed=int(time.time()) % 100000))
    if kind == "greedy":
        from blokus.agents.greedy_bot import GreedyLargestBot
        return ("bot", GreedyLargestBot(seed=int(time.time()) % 100000))
    if kind == "mobility":
        from blokus.agents.mobility_greedy_bot import MobilityGreedyBot
        return ("bot", MobilityGreedyBot(seed=int(time.time()) % 100000))

    if kind == "search":
        from blokus.agents.alphabeta_bot import AlphaBetaBot
        return ("bot", AlphaBetaBot.from_preset(entry["preset"],
                                                seed=int(time.time()) % 100000))

    if kind == "phaseA":
        from blokus.nn.agent_reinforce import PolicyNet
        from blokus.agents.policy_bot import PolicyBot
        net = PolicyNet()
        state = torch.load(entry["path"], map_location="cpu")
        state = state["policy_state"] if isinstance(state, dict) and "policy_state" in state else state
        net.load_state_dict(state)
        net.eval()
        return ("bot", PolicyBot(net, device="cpu", temperature=0.0))

    if kind in ("phaseB", "phaseC_raw"):
        from blokus.agents.pv_bot import PVBot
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

    from blokus.core.encoding import moves_to_tensors, state_to_planes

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
    from blokus.core.env_blokus_duo import BlokusDuoEnv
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
        from blokus.search.mcts import MCTS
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
