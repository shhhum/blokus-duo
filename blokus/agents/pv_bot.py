"""Wrap a `PolicyValueNet` for evaluation play (Phase B / Phase C bots)."""

from typing import Any, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from blokus.core.encoding import moves_to_tensors, state_to_planes


class PVBot:
    name = "pv"

    def __init__(
        self,
        net,
        device: str = "cpu",
        temperature: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.net = net
        self.device = device
        self.temperature = temperature  # 0 = greedy argmax
        self.rng = torch.Generator(device="cpu")
        self.rng.manual_seed(seed)

    @torch.no_grad()
    def choose(self, env: Any, player: int, legal: List[Tuple]) -> Optional[Tuple]:
        if not legal:
            return None
        planes = state_to_planes(env, player)
        piece_ids, orient_ids, cell_flat, cell_count = moves_to_tensors(env, legal)
        d = self.device
        planes_t = torch.from_numpy(planes).unsqueeze(0).to(d)
        piece_t = torch.from_numpy(piece_ids).unsqueeze(0).to(d)
        orient_t = torch.from_numpy(orient_ids).unsqueeze(0).to(d)
        cflat_t = torch.from_numpy(cell_flat).unsqueeze(0).to(d)
        ccount_t = torch.from_numpy(cell_count).unsqueeze(0).to(d)
        legal_mask = torch.ones((1, piece_ids.shape[0]), dtype=torch.bool, device=d)
        self.net.eval()
        logits, _value = self.net(planes_t, piece_t, orient_t, cflat_t, ccount_t, legal_mask)
        if self.temperature <= 0:
            idx = int(torch.argmax(logits, dim=-1).item())
        else:
            probs = F.softmax(logits / self.temperature, dim=-1).squeeze(0).cpu()
            idx = int(torch.multinomial(probs, 1, generator=self.rng).item())
        return legal[idx]
