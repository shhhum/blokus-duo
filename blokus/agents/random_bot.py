"""Uniformly-random Blokus opponent.

Used as the weakest benchmark in `benchmarks.evaluate`.
"""

import random
from typing import Any, List, Optional, Tuple


class RandomBot:
    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def choose(self, env: Any, player: int, legal: List[Tuple]) -> Optional[Tuple]:
        if not legal:
            return None
        return self.rng.choice(legal)
