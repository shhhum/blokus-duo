"""Wrap a trained policy so it can play in `benchmarks.evaluate`.

The trained policy expects POV-normalised planes (current player in channel 0)
and was trained with `select_action`. `PolicyBot` reuses the very same code
path but picks the argmax (or samples) without computing gradients.
"""

from typing import Any, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


class PolicyBot:
    name = "policy"

    def __init__(
        self,
        policy,
        device: str = "cpu",
        temperature: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.policy = policy
        self.device = device
        self.temperature = temperature  # 0 = greedy argmax
        self.rng = torch.Generator(device="cpu")
        self.rng.manual_seed(seed)

    @staticmethod
    def _planes_for(env: Any, player: int) -> np.ndarray:
        size = env.size
        board = env.board
        p0 = [[1 if board[y][x] == 1 else 0 for x in range(size)] for y in range(size)]
        p1 = [[1 if board[y][x] == 2 else 0 for x in range(size)] for y in range(size)]
        # Always render from current player's POV: channel 0 = own stones.
        if player == 0:
            own, opp = p0, p1
        else:
            own, opp = p1, p0
        turnp = [[0 for _ in range(size)] for _ in range(size)]
        return np.array([own, opp, turnp], dtype=np.float32)

    def choose(self, env: Any, player: int, legal: List[Tuple]) -> Optional[Tuple]:
        from blokus.nn.agent_reinforce import build_move_features
        if not legal:
            return None
        planes = self._planes_for(env, player)
        mf = build_move_features(legal, board_size=env.size)
        planes_t = torch.as_tensor(planes, dtype=torch.float32, device=self.device).unsqueeze(0)
        mf_t = torch.as_tensor(mf, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            self.policy.eval()
            logits = self.policy(planes_t, mf_t).squeeze(0)
        if self.temperature <= 0:
            idx = int(torch.argmax(logits).item())
        else:
            probs = F.softmax(logits / self.temperature, dim=-1).cpu()
            idx = int(torch.multinomial(probs, 1, generator=self.rng).item())
        return legal[idx]
