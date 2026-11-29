"""Board constants, fleet rules, 1D coordinate math, and MPI message tags."""

from typing import Dict, Tuple

REFEREE_RANK = 0

BOARD_SIDE = 15
BOARD_CELLS = BOARD_SIDE * BOARD_SIDE  # 225 flat cells; 2D grids are not used

CELL_EMPTY = 0
CELL_HIT = -1

# (ship_name, length, count_per_player)
FLEET_SPEC: Tuple[Tuple[str, int, int], ...] = (
    ("Carrier", 6, 1),
    ("Cruiser", 5, 2),
    ("Battleship", 4, 2),
    ("Submarine", 3, 3),
    ("Patrol boat", 2, 4),
)

SHIP_COUNT_BY_LENGTH: Dict[int, int] = {length: count for _, length, count in FLEET_SPEC}
SHIP_NAME_BY_LENGTH: Dict[int, str] = {length: name for name, length, _ in FLEET_SPEC}

# Canonical ship lengths ordered for deterministic ID assignment 1..12.
CANONICAL_SHIP_LENGTHS: Tuple[int, ...] = tuple(
    length for _, length, count in FLEET_SPEC for _ in range(count)
)

NUM_SHIPS = len(CANONICAL_SHIP_LENGTHS)          # 12
TOTAL_SHIP_CELLS = sum(CANONICAL_SHIP_LENGTHS)   # 41
MAX_VIOLATIONS = 3

# MPI point-to-point message tags
TAG_BOARD = 10
TAG_BOARD_ACK = 11
TAG_START = 12
TAG_SHOT = 13
TAG_RESULT = 14
TAG_END = 15
TAG_END_ACK = 16
TAG_PRINT_REQ = 17
TAG_PRINT_DONE = 18
TAG_OBJECTION = 19

ACK_ACCEPTED = 0
ACK_REJECTED = 1

# Shot evaluation codes carried in TAG_RESULT
RES_MISS = 0
RES_HIT = 1
RES_SUNK = 2
RES_GAME_OVER = 3
RES_REPEAT_CELL = 4
RES_OUT_OF_TURN = 5
RES_OUT_OF_RANGE = 6

INVALID_RESULT_CODES = frozenset((RES_REPEAT_CELL, RES_OUT_OF_TURN, RES_OUT_OF_RANGE))


def in_bounds(row: int, col: int) -> bool:
    return 0 <= row < BOARD_SIDE and 0 <= col < BOARD_SIDE


def cell_index(row: int, col: int) -> int:
    if not in_bounds(row, col):
        raise ValueError(f"Coordinates ({row}, {col}) outside {BOARD_SIDE}x{BOARD_SIDE} board.")
    return row * BOARD_SIDE + col


def cell_coords(index: int) -> Tuple[int, int]:
    if not 0 <= index < BOARD_CELLS:
        raise ValueError(f"Flat index {index} outside valid range 0..{BOARD_CELLS - 1}.")
    return index // BOARD_SIDE, index % BOARD_SIDE


def match_id_for_rank(rank: int) -> int:
    """Map player rank (1-based pairs) to 0-based match index."""
    if rank < 1:
        raise ValueError(f"Rank {rank} is not a player process.")
    return (rank - 1) // 2


def player_label(rank: int) -> str:
    if rank < 1:
        return "Ref"
    return chr(ord("A") + (rank - 1))


def match_players(match_idx: int) -> Tuple[int, int, str]:
    r0 = 2 * match_idx + 1
    r1 = r0 + 1
    return r0, r1, f"{player_label(r0)}-{player_label(r1)}"
