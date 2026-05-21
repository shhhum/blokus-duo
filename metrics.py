"""Lightweight metrics logger.

Writes one JSONL row per `log(...)` call to `<run_dir>/metrics.jsonl` and
mirrors a flat CSV at `<run_dir>/metrics.csv`. The CSV header is built on the
first call from the union of all keys seen so far, so adding new fields later
in training is safe (it just adds new columns).

There's also a small `mode_collapse_score` helper that takes a list of
`Counter`s of first-moves and reports the top-1 fraction. The training loop
keeps a sliding window of recent games and emits this every N episodes.
"""

import csv
import json
import os
import time
from collections import Counter
from typing import Any, Dict, Iterable, List


class MetricsLogger:
    def __init__(self, run_dir: str) -> None:
        self.run_dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        self.jsonl_path = os.path.join(run_dir, "metrics.jsonl")
        self.csv_path = os.path.join(run_dir, "metrics.csv")
        self._csv_keys: List[str] = []
        self._t0 = time.time()

    def log(self, **fields: Any) -> None:
        row = {"wall_s": time.time() - self._t0, **fields}
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        # CSV: append, growing column set as needed.
        for k in row:
            if k not in self._csv_keys:
                self._csv_keys.append(k)
        write_header = not os.path.exists(self.csv_path)
        with open(self.csv_path, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._csv_keys, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow(row)


def mode_collapse_score(first_moves: Iterable[Any]) -> float:
    """Fraction of the most common first-move in the sliding window. 1.0 means
    every game starts with the same move (terminal mode collapse)."""
    c: Counter = Counter(first_moves)
    if not c:
        return 0.0
    total = sum(c.values())
    return c.most_common(1)[0][1] / total
