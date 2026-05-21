"""REINFORCE agent for Blokus Duo (Phase A).

This module keeps the same lightweight policy network used historically, but
fixes the Phase A bugs identified during the survey:

- Move features no longer carry a constant `player_id` (planes are already
  POV-normalised in `train.py`). The feature vector is 7-D.
- A new `build_batch_loss` aggregates trajectories across many self-play
  episodes, then computes a *batched* advantage (subtract batch mean, divide by
  batch std). Within-trajectory normalisation is gone, so the win/loss sign is
  preserved across trajectories.
- An entropy bonus is added to the loss with a tunable coefficient. The caller
  is expected to anneal it across training.

The legacy single-trajectory helpers are retained as `loss_from_trajectories`
and `episode_update` so older callers don't break, but they are deprecated and
the new training loop should use `build_batch_loss`.
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# Phase A keeps the original tiny encoder for the smoke-test. Phase B replaces
# this with a proper spatial ResNet in `nets.py`.
class BoardEncoder(nn.Module):
    def __init__(self, in_ch: int = 3, hidden: int = 96):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 96, 3, padding=1)
        self.conv3 = nn.Conv2d(96, hidden, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.pool(x).flatten(1)
        return x


class MoveScorer(nn.Module):
    def __init__(self, board_dim: int = 96, move_dim: int = 24, hidden: int = 128):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(board_dim + move_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )

    def forward(self, board_embed: torch.Tensor, move_feats: torch.Tensor) -> torch.Tensor:
        B, M, _ = move_feats.shape
        bexp = board_embed.unsqueeze(1).expand(B, M, board_embed.shape[-1])
        x = torch.cat([bexp, move_feats], dim=-1)
        logits = self.fc(x).squeeze(-1)
        return logits


# Move features are 7-D (Phase A): cells/5, xmin, ymin, xmax, ymax, cx, cy.
MOVE_FEAT_DIM = 7


class PolicyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = BoardEncoder(in_ch=3, hidden=96)
        self.move_proj = nn.Sequential(
            nn.Linear(MOVE_FEAT_DIM, 48), nn.ReLU(), nn.Linear(48, 24)
        )
        self.scorer = MoveScorer(board_dim=96, move_dim=24, hidden=128)

    def forward(self, planes: torch.Tensor, move_features: torch.Tensor) -> torch.Tensor:
        be = self.encoder(planes)
        mf = self.move_proj(move_features)
        logits = self.scorer(be, mf)
        return logits


def build_move_features(moves, board_size: int) -> List[List[float]]:
    """Per-move feature vector. Phase A: bbox/centroid/size, no piece identity."""
    n = float(board_size)
    feats: List[List[float]] = []
    for _pid, _oid, _x, _y, cells in moves:
        xs = [cx for cx, _cy in cells]
        ys = [cy for _cx, cy in cells]
        piece_cells = len(cells) / 5.0
        xmin, xmax = min(xs) / n, max(xs) / n
        ymin, ymax = min(ys) / n, max(ys) / n
        cx = sum(xs) / len(xs) / n
        cy = sum(ys) / len(ys) / n
        feats.append([piece_cells, xmin, ymin, xmax, ymax, cx, cy])
    return feats


@dataclass
class Step:
    """One self-play decision retained for training."""

    logp: torch.Tensor
    entropy: torch.Tensor
    reward: float = 0.0  # set only at the terminal step (no smearing)


def select_action(
    policy: PolicyNet,
    planes,
    moves,
    device: str = "cpu",
) -> Tuple[Optional[int], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Sample a move and return (index, logp, entropy, probs)."""
    if len(moves) == 0:
        return None, None, None, None

    policy.train()  # ensure gradients flow

    planes_t = torch.as_tensor(planes, dtype=torch.float32, device=device).unsqueeze(0)
    mf = build_move_features(moves, board_size=14)
    mf_t = torch.as_tensor(mf, dtype=torch.float32, device=device).unsqueeze(0)

    logits = policy(planes_t, mf_t)  # [1, M]
    probs = F.softmax(logits, dim=-1)  # [1, M]
    dist = torch.distributions.Categorical(probs=probs.squeeze(0))
    idx = dist.sample()
    logp = dist.log_prob(idx)
    entropy = dist.entropy()

    return int(idx.item()), logp, entropy, probs.detach().squeeze(0)


class REINFORCE:
    """Mini-batch REINFORCE with entropy bonus and cross-trajectory baseline."""

    def __init__(
        self,
        lr: float = 1e-3,
        device: str = "cpu",
        gamma: float = 0.99,
        entropy_coef: float = 0.02,
        baseline_ema: float = 0.95,
        grad_clip: float = 1.0,
    ) -> None:
        self.device = device
        self.policy = PolicyNet().to(device)
        self.opt = optim.Adam(self.policy.parameters(), lr=lr)
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.baseline_ema = baseline_ema
        self.grad_clip = grad_clip
        self._baseline: Optional[float] = None  # running mean of returns

    # ----------------------------- public API ------------------------------ #
    def build_batch_loss(
        self,
        batch_trajectories: List[List[Step]],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute REINFORCE loss across many trajectories simultaneously.

        Steps:
        1. For each trajectory compute discounted returns G_t (only terminal
           step has a non-zero reward — no smearing).
        2. Subtract an EMA-tracked global baseline so the *sign* of the
           advantage tells us whether a trajectory was better than average.
        3. Normalise by the per-batch std of the centred returns.
        4. Loss = -mean(logp * advantage) - entropy_coef * mean(entropy).
        """
        all_logps: List[torch.Tensor] = []
        all_entropies: List[torch.Tensor] = []
        all_returns: List[float] = []

        for traj in batch_trajectories:
            if not traj:
                continue
            returns: List[float] = []
            G = 0.0
            for step in reversed(traj):
                G = step.reward + self.gamma * G
                returns.append(G)
            returns.reverse()
            for step, g in zip(traj, returns):
                if step.logp is None:
                    continue
                all_logps.append(step.logp)
                all_entropies.append(step.entropy)
                all_returns.append(g)

        if not all_logps:
            zero = torch.zeros((), device=self.device, requires_grad=True)
            return zero, {"loss": 0.0, "policy_loss": 0.0, "entropy": 0.0, "advantage_std": 0.0, "baseline": 0.0}

        returns_t = torch.tensor(all_returns, dtype=torch.float32, device=self.device)

        # EMA baseline updated once per batch.
        batch_mean = float(returns_t.mean().item())
        if self._baseline is None:
            self._baseline = batch_mean
        else:
            self._baseline = self.baseline_ema * self._baseline + (1.0 - self.baseline_ema) * batch_mean

        adv = returns_t - self._baseline
        adv_std = float(adv.std(unbiased=False).item())
        if adv_std > 1e-6:
            adv = adv / (adv_std + 1e-8)
        adv = adv.detach()  # advantages are constants w.r.t. policy

        logps_t = torch.stack(all_logps)
        entropies_t = torch.stack(all_entropies)
        policy_loss = -(logps_t * adv).mean()
        entropy_term = entropies_t.mean()
        loss = policy_loss - self.entropy_coef * entropy_term

        stats = {
            "loss": float(loss.item()),
            "policy_loss": float(policy_loss.item()),
            "entropy": float(entropy_term.item()),
            "advantage_std": adv_std,
            "baseline": float(self._baseline),
            "n_steps": float(len(all_logps)),
            "n_trajectories": float(sum(1 for t in batch_trajectories if t)),
        }
        return loss, stats

    def optimise(self, loss: torch.Tensor) -> None:
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.grad_clip)
        self.opt.step()

    # ----------------------------- legacy API ------------------------------ #
    # Retained so old call sites in train.py keep importing without errors,
    # but the new training loop uses `build_batch_loss` / `optimise`.
    def episode_update(self, trajectories):
        loss, _ = self.build_batch_loss([_legacy_to_steps(trajectories)])
        self.optimise(loss)
        return float(loss.detach().cpu())

    def loss_from_trajectories(self, trajectories):
        loss, _ = self.build_batch_loss([_legacy_to_steps(trajectories)])
        return loss


def _legacy_to_steps(trajectories) -> List[Step]:
    out: List[Step] = []
    if not trajectories:
        return out
    for t in trajectories:
        out.append(
            Step(
                logp=t.get("logp"),
                entropy=t.get("entropy") if t.get("entropy") is not None else torch.zeros((), device=t["logp"].device) if t.get("logp") is not None else torch.zeros(()),
                reward=float(t.get("reward", 0.0)),
            )
        )
    return out
