"""Shot selection policies operating on flat 1D enemy tracking boards."""

from array import array
import random
from typing import List, Optional

from board import ENEMY_UNKNOWN
from protocol import (
    BOARD_CELLS,
    BOARD_SIDE,
    RES_GAME_OVER,
    RES_HIT,
    RES_SUNK,
    SHIP_COUNT_BY_LENGTH,
    cell_coords,
    cell_index,
)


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


def _neighbors_1d(idx: int) -> List[int]:
    out: List[int] = []
    for delta in (-BOARD_SIDE, BOARD_SIDE, -1, 1):
        nbr = idx + delta
        if 0 <= nbr < BOARD_CELLS:
            out.append(nbr)
    return out


class HuntTargetSelector:
    """Target-neighbor queue after hits with 1D ship-density scoring in hunt mode."""

    def __init__(self, rng: random.Random) -> None:
        self._rng = rng
        self._active_hits: List[int] = []

    def _is_available(self, enemy_board: array, idx: int, pending_idx: int) -> bool:
        return enemy_board[idx] == ENEMY_UNKNOWN and idx != pending_idx

    def _target_candidates(self, enemy_board: array, pending_idx: int) -> List[int]:
        seen = set()
        candidates: List[int] = []
        for hit_idx in reversed(self._active_hits):
            for nbr in _neighbors_1d(hit_idx):
                if nbr not in seen and self._is_available(enemy_board, nbr, pending_idx):
                    seen.add(nbr)
                    candidates.append(nbr)
        return candidates

    def _hunt_best(self, enemy_board: array, pending_idx: int) -> Optional[int]:
        scores = array("i", [0] * BOARD_CELLS)
        for length, weight in SHIP_COUNT_BY_LENGTH.items():
            # Horizontal spans on 1D board
            for row in range(BOARD_SIDE):
                row_base = row * BOARD_SIDE
                for col in range(BOARD_SIDE - length + 1):
                    start = row_base + col
                    blocked = False
                    for offset in range(length):
                        cell = start + offset
                        if cell == pending_idx or enemy_board[cell] != ENEMY_UNKNOWN:
                            blocked = True
                            break
                    if not blocked:
                        for offset in range(length):
                            scores[start + offset] += weight

            # Vertical spans on 1D board
            for col in range(BOARD_SIDE):
                for row in range(BOARD_SIDE - length + 1):
                    blocked = False
                    for offset in range(length):
                        cell = cell_index(row + offset, col)
                        if cell == pending_idx or enemy_board[cell] != ENEMY_UNKNOWN:
                            blocked = True
                            break
                    if not blocked:
                        for offset in range(length):
                            scores[cell_index(row + offset, col)] += weight

        best_score = -1
        best_cells: List[int] = []
        for idx in range(BOARD_CELLS):
            if not self._is_available(enemy_board, idx, pending_idx):
                continue
            row, col = cell_coords(idx)
            parity_bonus = 2 if (row + col) % 2 == 0 else 0
            score = scores[idx] + parity_bonus
            if score > best_score:
                best_score = score
                best_cells = [idx]
            elif score == best_score:
                best_cells.append(idx)

        if not best_cells:
            return None
        return self._rng.choice(best_cells)

    def select_shot(self, enemy_board: array, pending_idx: int = -1) -> Optional[int]:
        if self._active_hits:
            targets = self._target_candidates(enemy_board, pending_idx)
            if targets:
                return targets[0]
        return self._hunt_best(enemy_board, pending_idx)

    def on_result(self, idx: int, code: int) -> None:
        if code == RES_HIT:
            if idx not in self._active_hits:
                self._active_hits.append(idx)
        elif code in (RES_SUNK, RES_GAME_OVER):
            # Ship sank; leave the current cluster and return to hunt mode.
            self._active_hits.clear()


def make_selector(name: str, rng: random.Random):
    if name == "random":
        return RandomShotSelector(rng)
    return HuntTargetSelector(rng)
