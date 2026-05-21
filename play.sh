#!/usr/bin/env bash
# Launch "Play Blokus Duo — Human vs Trained AI".
#
# Prepares an isolated venv (system torch + a pinned numpy<2 so torch 2.0.1's
# numpy bridge works), then starts the local inference server and opens the
# game in your browser.
set -euo pipefail
cd "$(dirname "$0")"

VENV=".venv-server"

# Pick an interpreter that already has torch (the .pt checkpoints need it).
pick_py() {
  for p in python3.9 /usr/bin/python3 python3; do
    if command -v "$p" >/dev/null 2>&1 && "$p" -c 'import importlib.util as u,sys; sys.exit(0 if u.find_spec("torch") else 1)' 2>/dev/null; then
      echo "$p"; return 0
    fi
  done
  return 1
}

if [ ! -x "$VENV/bin/python" ]; then
  echo "▸ First run — building $VENV (reuses system torch, pins numpy<2)…"
  PY="$(pick_py || true)"
  if [ -z "${PY:-}" ]; then
    echo "✗ Could not find a Python with torch installed (tried python3.9, /usr/bin/python3)."
    echo "  Install torch for one of those, or point this script at your training Python."
    exit 1
  fi
  "$PY" -m venv --system-site-packages "$VENV"
  "$VENV/bin/python" -m pip -q install --upgrade pip >/dev/null 2>&1 || true
  "$VENV/bin/python" -m pip -q install 'numpy<2'
fi

# Sanity-check the toolchain before serving (clear message beats a stack trace).
if ! "$VENV/bin/python" -c 'import warnings;warnings.filterwarnings("ignore");import torch,numpy' 2>/dev/null; then
  echo "✗ The venv can't import torch+numpy. Delete $VENV and re-run, or check your torch install."
  exit 1
fi

exec "$VENV/bin/python" -m blokus.server.serve
