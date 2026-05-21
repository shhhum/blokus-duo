"""PPO trainer for the Blokus Duo PolicyValueNet.

The rollout records per-step (planes, legal-moves encoding, chosen action,
log-prob, predicted value, immediate reward). Terminal score-diff is written
to the *last* step of each player's trajectory only (no reward smearing).

GAE is computed per-trajectory (each player owns ~15 steps of one game). The
PPO update minimises the standard clipped objective + value-loss + entropy
bonus, with padded batching over variable-length legal-move lists.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from blokus.core.encoding import MAX_CELLS, PLANE_COUNT
from blokus.nn.nets import PolicyValueNet


@dataclass
class RolloutStep:
    """One self-play decision retained for PPO training."""

    planes: np.ndarray              # [PLANE_COUNT, H, W]
    piece_ids: np.ndarray           # [M]
    orient_ids: np.ndarray          # [M]
    cell_flat: np.ndarray           # [M, MAX_CELLS]
    cell_count: np.ndarray          # [M]
    action_idx: int                 # index into the legal-moves list
    logp: float                     # log-prob of chosen action under behaviour policy
    value: float                    # critic estimate at rollout time
    reward: float = 0.0             # 0 except at terminal step of each player's traj
    player: int = 0                 # which player took this action


@dataclass
class Trajectory:
    """One player's sequence of `RolloutStep`s within a single self-play episode."""

    steps: List[RolloutStep] = field(default_factory=list)
    advantages: List[float] = field(default_factory=list)
    returns: List[float] = field(default_factory=list)


def compute_gae(
    rewards: List[float],
    values: List[float],
    bootstrap_value: float,
    gamma: float,
    lam: float,
) -> Tuple[List[float], List[float]]:
    """Standard GAE-λ advantages and returns. Treats the trajectory as ending
    in a terminal state (bootstrap_value = 0 for terminal)."""
    T = len(rewards)
    advantages = [0.0] * T
    next_value = bootstrap_value
    gae = 0.0
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * next_value - values[t]
        gae = delta + gamma * lam * gae
        advantages[t] = gae
        next_value = values[t]
    returns = [a + v for a, v in zip(advantages, values)]
    return advantages, returns


class PPOTrainer:
    def __init__(
        self,
        net: PolicyValueNet,
        device: str = "cpu",
        lr: float = 3e-4,
        gamma: float = 0.99,
        lam: float = 0.95,
        clip_eps: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
        max_grad_norm: float = 1.0,
        n_epochs: int = 4,
        minibatch_size: int = 64,
    ) -> None:
        self.net = net.to(device)
        self.device = device
        self.gamma = gamma
        self.lam = lam
        self.clip_eps = clip_eps
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef
        self.max_grad_norm = max_grad_norm
        self.n_epochs = n_epochs
        self.minibatch_size = minibatch_size
        self.opt = optim.Adam(self.net.parameters(), lr=lr)

    # -------------------------- forward (inference) -------------------------- #
    @torch.no_grad()
    def act(
        self,
        planes: np.ndarray,
        piece_ids: np.ndarray,
        orient_ids: np.ndarray,
        cell_flat: np.ndarray,
        cell_count: np.ndarray,
        deterministic: bool = False,
    ) -> Tuple[int, float, float, torch.Tensor]:
        """One-shot inference for self-play. Returns (action_idx, logp, value, probs)."""
        self.net.eval()
        d = self.device
        planes_t = torch.from_numpy(planes).unsqueeze(0).to(d)
        piece_t = torch.from_numpy(piece_ids).unsqueeze(0).to(d)
        orient_t = torch.from_numpy(orient_ids).unsqueeze(0).to(d)
        cell_flat_t = torch.from_numpy(cell_flat).unsqueeze(0).to(d)
        cell_count_t = torch.from_numpy(cell_count).unsqueeze(0).to(d)
        legal_mask = torch.ones((1, piece_ids.shape[0]), dtype=torch.bool, device=d)
        logits, value = self.net(planes_t, piece_t, orient_t, cell_flat_t, cell_count_t, legal_mask)
        probs = F.softmax(logits, dim=-1)
        if deterministic:
            idx = int(torch.argmax(probs, dim=-1).item())
        else:
            dist = torch.distributions.Categorical(probs=probs.squeeze(0))
            idx = int(dist.sample().item())
        logp = float(torch.log(probs.squeeze(0)[idx] + 1e-12).item())
        return idx, logp, float(value.item()), probs.squeeze(0).detach().cpu()

    # ----------------------------- GAE assembly ----------------------------- #
    def finalise_trajectories(
        self, trajectories: List[Trajectory]
    ) -> Dict[str, np.ndarray]:
        """Compute advantages/returns and flatten into arrays for batched updates."""
        for traj in trajectories:
            if not traj.steps:
                continue
            rewards = [s.reward for s in traj.steps]
            values = [s.value for s in traj.steps]
            adv, ret = compute_gae(rewards, values, 0.0, self.gamma, self.lam)
            traj.advantages = adv
            traj.returns = ret

        # Flatten.
        flat_steps: List[RolloutStep] = []
        flat_adv: List[float] = []
        flat_ret: List[float] = []
        for traj in trajectories:
            for step, a, r in zip(traj.steps, traj.advantages, traj.returns):
                flat_steps.append(step)
                flat_adv.append(a)
                flat_ret.append(r)

        return {"steps": flat_steps, "adv": np.array(flat_adv, dtype=np.float32), "ret": np.array(flat_ret, dtype=np.float32)}

    # ----------------------------- PPO update ----------------------------- #
    def _build_batch(
        self,
        steps: List[RolloutStep],
        indices: np.ndarray,
    ) -> Dict[str, torch.Tensor]:
        """Stack a minibatch of steps into padded tensors (one M_max per minibatch)."""
        d = self.device
        sel = [steps[i] for i in indices]
        B = len(sel)
        H = sel[0].planes.shape[1]
        W = sel[0].planes.shape[2]
        # Pad to max move count in this minibatch (capped softly).
        M_max = max(s.piece_ids.shape[0] for s in sel)

        planes = np.zeros((B, PLANE_COUNT, H, W), dtype=np.float32)
        piece = np.zeros((B, M_max), dtype=np.int64)
        orient = np.zeros((B, M_max), dtype=np.int64)
        cflat = np.zeros((B, M_max, MAX_CELLS), dtype=np.int64)
        ccount = np.zeros((B, M_max), dtype=np.int64)
        legal = np.zeros((B, M_max), dtype=bool)
        action = np.zeros((B,), dtype=np.int64)
        old_logp = np.zeros((B,), dtype=np.float32)

        for i, s in enumerate(sel):
            M = s.piece_ids.shape[0]
            planes[i] = s.planes
            piece[i, :M] = s.piece_ids
            orient[i, :M] = s.orient_ids
            cflat[i, :M] = s.cell_flat
            ccount[i, :M] = s.cell_count
            legal[i, :M] = True
            action[i] = s.action_idx
            old_logp[i] = s.logp

        return {
            "planes": torch.from_numpy(planes).to(d),
            "piece": torch.from_numpy(piece).to(d),
            "orient": torch.from_numpy(orient).to(d),
            "cflat": torch.from_numpy(cflat).to(d),
            "ccount": torch.from_numpy(ccount).to(d),
            "legal": torch.from_numpy(legal).to(d),
            "action": torch.from_numpy(action).to(d),
            "old_logp": torch.from_numpy(old_logp).to(d),
        }

    def update(self, flat: Dict[str, np.ndarray]) -> Dict[str, float]:
        steps: List[RolloutStep] = flat["steps"]
        advantages = flat["adv"]
        returns = flat["ret"]
        N = len(steps)
        if N == 0:
            return {"ppo/loss": 0.0, "ppo/policy_loss": 0.0, "ppo/value_loss": 0.0, "ppo/entropy": 0.0, "ppo/clipfrac": 0.0, "ppo/n": 0}

        # Normalise advantages globally — standard PPO trick.
        adv_mean = float(np.mean(advantages))
        adv_std = float(np.std(advantages))
        adv_norm = (advantages - adv_mean) / (adv_std + 1e-8)

        ret_t = torch.from_numpy(returns).to(self.device)
        adv_t = torch.from_numpy(adv_norm.astype(np.float32)).to(self.device)

        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "clipfrac": 0.0, "approx_kl": 0.0, "n_updates": 0}
        self.net.train()

        for epoch in range(self.n_epochs):
            idx_perm = np.random.permutation(N)
            for start in range(0, N, self.minibatch_size):
                mb = idx_perm[start: start + self.minibatch_size]
                batch = self._build_batch(steps, mb)
                logits, value = self.net(
                    batch["planes"], batch["piece"], batch["orient"],
                    batch["cflat"], batch["ccount"], batch["legal"],
                )
                # New policy log-probs at the chosen actions.
                logprob_all = F.log_softmax(logits, dim=-1)
                new_logp = logprob_all.gather(1, batch["action"].unsqueeze(-1)).squeeze(-1)
                old_logp = batch["old_logp"]
                ratio = torch.exp(new_logp - old_logp)

                mb_adv = adv_t[mb]
                mb_ret = ret_t[mb]
                unclipped = ratio * mb_adv
                clipped = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * mb_adv
                policy_loss = -torch.min(unclipped, clipped).mean()

                value_loss = F.mse_loss(value, mb_ret)

                probs_all = F.softmax(logits, dim=-1)
                # Stable entropy: at padded positions probs = 0 and log_probs = -inf,
                # so probs * log_probs = 0 * (-inf) = NaN. Replace log_probs at masked
                # positions with 0 — the product is then 0 * 0 = 0, which is the
                # correct contribution (probs is exactly 0 at those positions).
                logp_safe = logprob_all.masked_fill(~batch["legal"], 0.0)
                ent = -(probs_all * logp_safe).sum(dim=-1).mean()

                loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * ent

                if not torch.isfinite(loss):
                    # Skip this step rather than corrupt BN running stats.
                    self.opt.zero_grad()
                    continue

                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.opt.step()

                with torch.no_grad():
                    clipfrac = ((ratio - 1.0).abs() > self.clip_eps).float().mean().item()
                    approx_kl = (old_logp - new_logp).mean().item()
                stats["policy_loss"] += float(policy_loss.item())
                stats["value_loss"] += float(value_loss.item())
                stats["entropy"] += float(ent.item())
                stats["clipfrac"] += float(clipfrac)
                stats["approx_kl"] += float(approx_kl)
                stats["n_updates"] += 1

        for k in ("policy_loss", "value_loss", "entropy", "clipfrac", "approx_kl"):
            if stats["n_updates"]:
                stats[k] /= stats["n_updates"]
        return {f"ppo/{k}": v for k, v in stats.items()}
