"""Policy-value network (Phase B and Phase C).

Architecture:

- **Trunk**: Conv 11->C, then `n_blocks` residual blocks of (3x3 Conv, BN, ReLU,
  3x3 Conv, BN, residual, ReLU) at width C. Output is `[B, C, H, W]`. No global
  pool, so spatial structure is preserved through to the policy head.

- **Per-move embedding**: each legal move contributes
    * `piece_id` (long) -> learned embedding (dim 16)
    * `orient_id` (long) -> learned embedding (dim 8)
    * Mean of trunk features at the move's `cells` -> dim C
  These are concatenated and run through a small MLP whose final scalar is the
  policy *logit* for that move.

- **Value head**: 1x1 conv -> 32 channels, global avg pool, MLP, tanh.

The forward pass works in batched form with padding: a state contributes M_i
legal moves, all states in a batch are padded to M_max and a boolean mask is
used to ignore padding in the softmax / log-prob computation.

This network is shared between Phase B (PPO) and Phase C (AlphaZero-style
MCTS). Only the depth/width is varied.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from blokus.core.encoding import MAX_CELLS, MAX_ORIENTATIONS, PLANE_COUNT, TOTAL_PIECES


@dataclass
class NetConfig:
    n_blocks: int = 5
    channels: int = 64
    piece_emb: int = 16
    orient_emb: int = 8
    value_channels: int = 32
    move_head_hidden: int = 128


class ResBlock(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(x + y)


class PolicyValueNet(nn.Module):
    def __init__(self, cfg: Optional[NetConfig] = None, board_size: int = 14) -> None:
        super().__init__()
        cfg = cfg or NetConfig()
        self.cfg = cfg
        self.board_size = board_size

        # Trunk.
        self.stem = nn.Sequential(
            nn.Conv2d(PLANE_COUNT, cfg.channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(cfg.channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[ResBlock(cfg.channels) for _ in range(cfg.n_blocks)])

        # Policy head — per-move scoring.
        self.piece_emb = nn.Embedding(TOTAL_PIECES, cfg.piece_emb)
        self.orient_emb = nn.Embedding(MAX_ORIENTATIONS, cfg.orient_emb)
        feat_in = cfg.channels + cfg.piece_emb + cfg.orient_emb
        self.move_mlp = nn.Sequential(
            nn.Linear(feat_in, cfg.move_head_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.move_head_hidden, 1),
        )

        # Value head.
        self.value_conv = nn.Conv2d(cfg.channels, cfg.value_channels, 1, bias=False)
        self.value_bn = nn.BatchNorm2d(cfg.value_channels)
        self.value_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.value_mlp = nn.Sequential(
            nn.Linear(cfg.value_channels, cfg.value_channels),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.value_channels, 1),
        )

    # ------------------------------- forward ------------------------------ #
    def trunk(self, planes: torch.Tensor) -> torch.Tensor:
        """planes: [B, PLANE_COUNT, H, W] -> [B, C, H, W]."""
        x = self.stem(planes)
        x = self.blocks(x)
        return x

    def value(self, trunk_feats: torch.Tensor) -> torch.Tensor:
        """Returns [B] in [-1, 1] (current-player POV)."""
        v = F.relu(self.value_bn(self.value_conv(trunk_feats)))
        v = self.value_pool(v).flatten(1)
        v = self.value_mlp(v).squeeze(-1)
        return torch.tanh(v)

    def policy_logits(
        self,
        trunk_feats: torch.Tensor,
        piece_ids: torch.Tensor,
        orient_ids: torch.Tensor,
        cell_flat: torch.Tensor,
        cell_count: torch.Tensor,
        legal_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute policy logits for variable-length move lists with padding.

        Shapes:
            trunk_feats : [B, C, H, W]
            piece_ids   : [B, M] long
            orient_ids  : [B, M] long
            cell_flat   : [B, M, K] long      (K = MAX_CELLS)
            cell_count  : [B, M]   long       (real # cells per move)
            legal_mask  : [B, M]   bool       (True = real move)
        Returns:
            logits      : [B, M] float        (padding positions = -inf)
        """
        B, C, H, W = trunk_feats.shape
        M = piece_ids.shape[1]
        K = cell_flat.shape[2]

        # Flatten trunk into [B, C, H*W] then gather along last dim.
        flat = trunk_feats.view(B, C, H * W)
        # Build a per-element index that points to (b, :, cell_idx).
        # Use gather: expand cell_flat to [B, C, M*K] with same indices along C.
        idx = cell_flat.view(B, 1, M * K).expand(B, C, M * K)
        gathered = torch.gather(flat, dim=2, index=idx)  # [B, C, M*K]
        gathered = gathered.view(B, C, M, K).permute(0, 2, 3, 1)  # [B, M, K, C]

        # Mask padding cells (k >= cell_count) to zero before averaging.
        ar = torch.arange(K, device=cell_flat.device).view(1, 1, K)
        cell_mask = (ar < cell_count.unsqueeze(-1)).float()  # [B, M, K]
        cell_mask = cell_mask.unsqueeze(-1)  # [B, M, K, 1]
        gathered = gathered * cell_mask
        # Mean over valid cells (use clamp to avoid div-by-zero).
        denom = cell_count.clamp(min=1).unsqueeze(-1).float()  # [B, M, 1]
        move_feats = gathered.sum(dim=2) / denom  # [B, M, C]

        # Side embeddings.
        pe = self.piece_emb(piece_ids)  # [B, M, piece_emb]
        oe = self.orient_emb(orient_ids)  # [B, M, orient_emb]

        feats = torch.cat([move_feats, pe, oe], dim=-1)  # [B, M, C+piece+orient]
        logits = self.move_mlp(feats).squeeze(-1)  # [B, M]

        # Mask padded (non-legal) positions to -inf so softmax ignores them.
        logits = logits.masked_fill(~legal_mask, float("-inf"))
        return logits

    def forward(
        self,
        planes: torch.Tensor,
        piece_ids: torch.Tensor,
        orient_ids: torch.Tensor,
        cell_flat: torch.Tensor,
        cell_count: torch.Tensor,
        legal_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.trunk(planes)
        logits = self.policy_logits(feats, piece_ids, orient_ids, cell_flat, cell_count, legal_mask)
        value = self.value(feats)
        return logits, value
