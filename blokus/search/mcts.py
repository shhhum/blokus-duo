"""PUCT Monte-Carlo Tree Search for the Blokus Duo policy-value net.

Single-threaded, single-leaf evaluation. Each `Node` owns a deep copy of the
environment state at that node, so we trade some memory for avoiding repeated
env clones along the selection path.

Algorithm (AlphaZero-style):

- Selection: from the root descend by maximising
  `Q(s, a) + c_puct * P(s, a) * sqrt(sum_b N(s, b)) / (1 + N(s, a))`.
- Expansion: when a leaf is reached, query the policy-value net on its state.
  Use the softmax over legal moves as priors `P`, the value as the leaf value.
- Backup: walk back up the path, flipping sign at every step (it's a 2-player
  zero-sum game and value is always "to-move POV").

Root noise (`Dirichlet(α)` mixed in at fraction `ε`) is added once when the
search starts, exactly like AlphaZero.

Public API:
- `run(env, root_player) -> Node` returns the searched root.
- `policy_target(root) -> np.ndarray` returns the visit-count distribution
  used as the training target for the policy head.
- `pick_action(root, temperature) -> int` samples a move index from
  `N(s, a)^(1/T)` and returns it.
"""

from __future__ import annotations

import copy
import math
from typing import Any, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from blokus.core.encoding import moves_to_tensors, state_to_planes


class Node:
    __slots__ = ("env", "player", "legal_moves", "P", "N", "W", "Q", "children",
                 "expanded", "terminal", "value", "_legal_tuples")

    def __init__(self, env: Any, player: int) -> None:
        self.env = env
        self.player = player
        self.legal_moves: List[Tuple] = []
        self._legal_tuples: List[Tuple] = []
        self.P: Optional[np.ndarray] = None  # priors, [M]
        self.N: Optional[np.ndarray] = None  # visit counts, [M]
        self.W: Optional[np.ndarray] = None  # sum of values, [M]
        self.Q: Optional[np.ndarray] = None  # mean values, [M]
        self.children: List[Optional[Node]] = []
        self.expanded: bool = False
        self.terminal: bool = False
        self.value: float = 0.0  # leaf value (to-move POV)


def _flip_value(v: float) -> float:
    return -v


class MCTS:
    def __init__(
        self,
        net: torch.nn.Module,
        device: str = "cpu",
        sims: int = 200,
        c_puct: float = 1.5,
        dirichlet_alpha: float = 0.3,
        dirichlet_eps: float = 0.25,
        add_dirichlet_at_root: bool = True,
    ) -> None:
        self.net = net
        self.device = device
        self.sims = sims
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.add_dirichlet_at_root = add_dirichlet_at_root

    # ----------------------------- expansion ----------------------------- #
    @torch.no_grad()
    def _evaluate(self, env: Any, player: int) -> Tuple[np.ndarray, float, List[Tuple]]:
        """Return (priors over legal moves, scalar value, legal-moves list)."""
        legal = env.legal_moves(player)
        if not legal:
            return np.zeros((0,), dtype=np.float32), 0.0, legal
        planes = state_to_planes(env, player)
        piece_ids, orient_ids, cell_flat, cell_count = moves_to_tensors(env, legal)
        d = self.device
        self.net.eval()
        planes_t = torch.from_numpy(planes).unsqueeze(0).to(d)
        piece_t = torch.from_numpy(piece_ids).unsqueeze(0).to(d)
        orient_t = torch.from_numpy(orient_ids).unsqueeze(0).to(d)
        cflat_t = torch.from_numpy(cell_flat).unsqueeze(0).to(d)
        ccount_t = torch.from_numpy(cell_count).unsqueeze(0).to(d)
        legal_mask = torch.ones((1, len(legal)), dtype=torch.bool, device=d)
        logits, value = self.net(planes_t, piece_t, orient_t, cflat_t, ccount_t, legal_mask)
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy().astype(np.float32)
        return probs, float(value.item()), legal

    def _expand(self, node: Node, add_root_noise: bool = False) -> float:
        """Expand a leaf node in-place; return its value (to-move POV)."""
        if node.env.is_terminal():
            node.terminal = True
            s_own = node.env.scores[node.player]
            s_opp = node.env.scores[1 - node.player]
            node.value = 1.0 if s_own > s_opp else (-1.0 if s_own < s_opp else 0.0)
            node.expanded = True
            node.legal_moves = []
            node.P = np.zeros((0,), dtype=np.float32)
            node.N = np.zeros((0,), dtype=np.int32)
            node.W = np.zeros((0,), dtype=np.float32)
            node.Q = np.zeros((0,), dtype=np.float32)
            node.children = []
            return node.value

        probs, value, legal = self._evaluate(node.env, node.player)

        if len(legal) == 0:
            # No moves but not terminal: only one side has run out. Player passes.
            node.expanded = True
            node.legal_moves = []
            node.P = np.zeros((0,), dtype=np.float32)
            node.N = np.zeros((0,), dtype=np.int32)
            node.W = np.zeros((0,), dtype=np.float32)
            node.Q = np.zeros((0,), dtype=np.float32)
            node.children = []
            node.value = value
            return value

        if add_root_noise and self.add_dirichlet_at_root:
            noise = np.random.dirichlet([self.dirichlet_alpha] * len(legal)).astype(np.float32)
            probs = (1.0 - self.dirichlet_eps) * probs + self.dirichlet_eps * noise

        node.legal_moves = legal
        node.P = probs
        node.N = np.zeros((len(legal),), dtype=np.int32)
        node.W = np.zeros((len(legal),), dtype=np.float32)
        node.Q = np.zeros((len(legal),), dtype=np.float32)
        node.children = [None] * len(legal)
        node.expanded = True
        node.value = value
        return value

    # ----------------------------- selection ----------------------------- #
    def _select(self, node: Node) -> int:
        """Return the index of the child with the highest PUCT score."""
        total_n = int(node.N.sum())
        sqrt_total = math.sqrt(total_n + 1)
        # vectorised PUCT
        u = self.c_puct * node.P * sqrt_total / (1.0 + node.N)
        score = node.Q + u
        return int(np.argmax(score))

    # ----------------------------- single sim ----------------------------- #
    def _simulate(self, root: Node) -> None:
        """One PUCT iteration from `root` to a leaf, expand, then back up."""
        path: List[Tuple[Node, int]] = []  # (node, child_idx) pairs
        node = root
        while node.expanded and node.legal_moves:
            idx = self._select(node)
            path.append((node, idx))
            child = node.children[idx]
            if child is None:
                # Create child by applying the move to a copy of the env.
                child_env = copy.deepcopy(node.env)
                child_env.step(node.legal_moves[idx])
                child = Node(child_env, 1 - node.player)
                node.children[idx] = child
            node = child
            if not node.expanded:
                break
            if node.legal_moves == [] and not node.terminal:
                # Forced pass — apply and continue.
                pass_env = copy.deepcopy(node.env)
                pass_env.step(None)
                # Treat as edge: replace `node` with one for the next player.
                node = Node(pass_env, 1 - node.player)
                # No edge stored; the descent ends here.
                break

        if not node.expanded:
            leaf_value = self._expand(node)
        else:
            leaf_value = node.value  # terminal or pass-already-evaluated

        # Backup. `leaf_value` is from `node`'s to-move POV. At each step in
        # path, we recorded the child idx of `node_parent`; the child is the
        # *next* player. So the value at `node_parent.player` is `-leaf_value`
        # if there's exactly one player flip between leaf and parent. With a
        # 2-player alternating game, every step flips sign.
        v = leaf_value
        for parent, idx in reversed(path):
            v = _flip_value(v)
            parent.N[idx] += 1
            parent.W[idx] += v
            parent.Q[idx] = parent.W[idx] / parent.N[idx]

    # --------------------------------- run --------------------------------- #
    def run(self, env: Any, root_player: int) -> Node:
        root = Node(copy.deepcopy(env), root_player)
        self._expand(root, add_root_noise=True)
        for _ in range(self.sims):
            self._simulate(root)
        return root


def policy_target(root: Node) -> np.ndarray:
    """Visit-count training target (un-temperatured)."""
    if root.N is None or root.N.sum() == 0:
        return np.zeros((0,), dtype=np.float32)
    return root.N.astype(np.float32) / root.N.sum()


def pick_action(root: Node, temperature: float = 1.0, rng: Optional[np.random.Generator] = None) -> int:
    if rng is None:
        rng = np.random.default_rng()
    if root.N is None or len(root.N) == 0:
        return -1
    if temperature <= 1e-6:
        return int(np.argmax(root.N))
    # N^(1/T) softmax
    counts = root.N.astype(np.float64)
    counts = np.power(counts, 1.0 / temperature)
    probs = counts / counts.sum()
    return int(rng.choice(len(probs), p=probs))
