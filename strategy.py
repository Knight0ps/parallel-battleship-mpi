"""Shot selection policies operating on flat 1D enemy tracking boards."""

from array import array
import random
from typing import Optional

from board import ENEMY_UNKNOWN
from protocol import BOARD_CELLS


class RandomShotSelector:
    """Uniform random selector over unvisited 1D board cells."""

    def __init__(self, rng: random.Random) -> None:
        self._rng = rng

    def select_shot(self, enemy_board: array, pending_idx: int = -1) -> Optional[int]:
        candidates = [
            idx
            for idx in range(BOARD_CELLS)
            if enemy_board[idx] == ENEMY_UNKNOWN and idx != pending_idx
        ]
        if not candidates:
            return None
        return self._rng.choice(candidates)

    def on_result(self, idx: int, code: int) -> None:
        pass
