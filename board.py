"""Flat 1D board construction, random fleet placement, and file parsing."""

from array import array
import random
from typing import List, Optional

from protocol import (
    BOARD_CELLS,
    BOARD_SIDE,
    CANONICAL_SHIP_LENGTHS,
    CELL_EMPTY,
    CELL_HIT,
    cell_index,
)

ENEMY_UNKNOWN = 0
ENEMY_MISS = -2
ENEMY_HIT = -1


def new_board(fill: int = CELL_EMPTY) -> array:
    return array("i", [fill] * BOARD_CELLS)


def _can_place(board: array, row: int, col: int, length: int, horizontal: bool) -> bool:
    if horizontal:
        if col + length > BOARD_SIDE:
            return False
        base = cell_index(row, col)
        for offset in range(length):
            if board[base + offset] != CELL_EMPTY:
                return False
        return True

    if row + length > BOARD_SIDE:
        return False
    for offset in range(length):
        if board[cell_index(row + offset, col)] != CELL_EMPTY:
            return False
    return True


def _write_ship(board: array, row: int, col: int, length: int, horizontal: bool, ship_id: int) -> None:
    if horizontal:
        base = cell_index(row, col)
        for offset in range(length):
            board[base + offset] = ship_id
    else:
        for offset in range(length):
            board[cell_index(row + offset, col)] = ship_id


def generate_random_board(rng: Optional[random.Random] = None) -> array:
    """Place all 12 ships without overlap or diagonal spans on a 1D board."""
    gen = rng if rng is not None else random.Random()

    while True:
        board = new_board()
        placed_all = True
        for ship_id, length in enumerate(CANONICAL_SHIP_LENGTHS, start=1):
            placed = False
            for _ in range(250):
                horizontal = bool(gen.getrandbits(1))
                max_row = BOARD_SIDE - 1 if horizontal else BOARD_SIDE - length
                max_col = BOARD_SIDE - length if horizontal else BOARD_SIDE - 1
                row = gen.randint(0, max_row)
                col = gen.randint(0, max_col)
                if _can_place(board, row, col, length, horizontal):
                    _write_ship(board, row, col, length, horizontal, ship_id)
                    placed = True
                    break
            if not placed:
                placed_all = False
                break
        if placed_all:
            return board


def load_board_file(path: str) -> array:
    """Load 225 whitespace-delimited cell integers from a plain-text board file."""
    tokens: List[int] = []
    with open(path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            for part in line.split():
                tokens.append(int(part))

    if len(tokens) != BOARD_CELLS:
        raise ValueError(f"Expected {BOARD_CELLS} board cells in {path}, found {len(tokens)}.")
    return array("i", tokens)


def _cell_symbol(val: int, is_enemy_view: bool) -> str:
    if is_enemy_view:
        if val == ENEMY_HIT:
            return "X"
        if val == ENEMY_MISS:
            return "o"
        return "."

    if val == CELL_EMPTY:
        return "."
    if val == CELL_HIT:
        return "X"
    if 1 <= val <= 9:
        return str(val)
    return chr(ord("A") + (val - 10))


def format_board(board: array, header: str, is_enemy_view: bool = False) -> str:
    col_hdr = "    " + " ".join(f"{c:2d}" for c in range(BOARD_SIDE))
    lines = [header, col_hdr]
    for row in range(BOARD_SIDE):
        row_cells = [
            f" {_cell_symbol(board[cell_index(row, col)], is_enemy_view)}"
            for col in range(BOARD_SIDE)
        ]
        lines.append(f"{row:2d} |" + " ".join(row_cells))
    return "\n".join(lines)
