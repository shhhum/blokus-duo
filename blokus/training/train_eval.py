"""Train the Phase D.2 evaluation network — supervised regression.

Fits the EvalNet to predict each self-play position's final score margin,
keeps the lowest-validation-loss weights, and exports them for torch-free
search inference.

    python -m blokus.training.train_eval --data runs/nnue/data.npz

Run with the server venv (torch + numpy).
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

from blokus.nn.eval_net import INPUT_DIM, EvalNet, export_npz


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the NNUE eval network")
    ap.add_argument("--data", default="runs/nnue/data.npz")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="blokus/search/nnue_weights.npz")
    ap.add_argument("--ckpt", default="runs/nnue/eval_net.pt")
    args = ap.parse_args()

    blob = np.load(args.data)
    X = blob["X"].reshape(blob["X"].shape[0], -1).astype(np.float32)
    y = blob["y"].astype(np.float32)
    assert X.shape[1] == INPUT_DIM, \
        "feature size %d != expected %d" % (X.shape[1], INPUT_DIM)
    n = len(y)
    print("dataset: %d positions x %d features" % (n, X.shape[1]), flush=True)

    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    X, y = X[perm], y[perm]
    n_val = max(1, n // 20)
    x_tr = torch.from_numpy(X[n_val:])
    y_tr = torch.from_numpy(y[n_val:])
    x_va = torch.from_numpy(X[:n_val])
    y_va = torch.from_numpy(y[:n_val])

    net = EvalNet()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-5)
    loss_fn = torch.nn.MSELoss()

    best_val = float("inf")
    best_state = None
    n_tr = len(y_tr)
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        net.train()
        order = torch.randperm(n_tr)
        running = 0.0
        for s in range(0, n_tr, args.batch):
            batch = order[s:s + args.batch]
            opt.zero_grad()
            loss = loss_fn(net(x_tr[batch]), y_tr[batch])
            loss.backward()
            opt.step()
            running += loss.item() * len(batch)
        net.eval()
        with torch.no_grad():
            val = loss_fn(net(x_va), y_va).item()
        if val < best_val:
            best_val = val
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0:
            print("  epoch %2d  train_mse=%.4f  val_mse=%.4f"
                  % (epoch, running / n_tr, val), flush=True)

    net.load_state_dict(best_state)
    baseline = float(((y_va - y_va.mean()) ** 2).mean())
    print("done in %.0fs  —  best val_mse=%.4f  (predict-the-mean = %.4f)"
          % (time.time() - t0, best_val, baseline), flush=True)

    for path in (args.ckpt, args.out):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(net.state_dict(), args.ckpt)
    export_npz(net, args.out)
    print("checkpoint -> %s\nweights    -> %s" % (args.ckpt, args.out))


if __name__ == "__main__":
    main()
