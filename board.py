"""Flat 1D board construction, random fleet placement, and file parsing."""

from array import array
from concurrent.futures import ThreadPoolExecutor
import random
from typing import Dict, List, Optional, Sequence, Tuple

from protocol import (
    BOARD_CELLS,
    BOARD_SIDE,
    CANONICAL_SHIP_LENGTHS,
    CELL_EMPTY,
    CELL_HIT,
    NUM_SHIPS,
    SHIP_COUNT_BY_LENGTH,
    TOTAL_SHIP_CELLS,
    cell_coords,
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


def validate_board(board: array) -> Tuple[bool, str, array]:
    """Validate ship counts, straight-line contiguity, and 41-cell total on a 1D board."""
    empty_lengths = array("i", [0] * NUM_SHIPS)
    if len(board) != BOARD_CELLS:
        return False, f"expected {BOARD_CELLS} cells, got {len(board)}", empty_lengths

    counts = array("i", [0] * NUM_SHIPS)
    min_rows = array("i", [BOARD_SIDE] * NUM_SHIPS)
    max_rows = array("i", [-1] * NUM_SHIPS)
    min_cols = array("i", [BOARD_SIDE] * NUM_SHIPS)
    max_cols = array("i", [-1] * NUM_SHIPS)
    occupied = 0

    for idx in range(BOARD_CELLS):
        val = board[idx]
        if val < 0 or val > NUM_SHIPS:
            return False, f"cell {idx} has out-of-range value {val}", empty_lengths
        if val == CELL_EMPTY:
            continue

        occupied += 1
        slot = val - 1
        row, col = cell_coords(idx)
        counts[slot] += 1
        if row < min_rows[slot]:
            min_rows[slot] = row
        if row > max_rows[slot]:
            max_rows[slot] = row
        if col < min_cols[slot]:
            min_cols[slot] = col
        if col > max_cols[slot]:
            max_cols[slot] = col

    if occupied != TOTAL_SHIP_CELLS:
        return False, f"expected {TOTAL_SHIP_CELLS} occupied cells, got {occupied}", empty_lengths

    histogram: Dict[int, int] = {}
    for slot in range(NUM_SHIPS):
        length = counts[slot]
        if length == 0:
            return False, f"ship {slot + 1} is missing", empty_lengths

        row_span = max_rows[slot] - min_rows[slot] + 1
        col_span = max_cols[slot] - min_cols[slot] + 1
        is_horiz = row_span == 1 and col_span == length
        is_vert = col_span == 1 and row_span == length
        if not (is_horiz or is_vert):
            return False, f"ship {slot + 1} is not a contiguous straight line", empty_lengths

        histogram[length] = histogram.get(length, 0) + 1

    if histogram != SHIP_COUNT_BY_LENGTH:
        return False, f"invalid ship length counts {histogram}", empty_lengths

    return True, "ok", counts


def _validate_ship_slice(
    board: array,
    ship_ids: Sequence[int],
) -> Tuple[bool, str, Dict[int, int]]:
    """Verify straight-line contiguity for a subset of ship IDs on a 1D board."""
    lengths_by_id: Dict[int, int] = {}
    for ship_id in ship_ids:
        count = 0
        min_r, max_r = BOARD_SIDE, -1
        min_c, max_c = BOARD_SIDE, -1
        for idx in range(BOARD_CELLS):
            if board[idx] == ship_id:
                count += 1
                r, c = cell_coords(idx)
                if r < min_r:
                    min_r = r
                if r > max_r:
                    max_r = r
                if c < min_c:
                    min_c = c
                if c > max_c:
                    max_c = c
        if count == 0:
            return False, f"ship {ship_id} is missing", {}
        r_span = max_r - min_r + 1
        c_span = max_c - min_c + 1
        if not ((r_span == 1 and c_span == count) or (c_span == 1 and r_span == count)):
            return False, f"ship {ship_id} is not a contiguous straight line", {}
        lengths_by_id[ship_id] = count
    return True, "ok", lengths_by_id


def validate_board_threaded(board: array, num_threads: int = 1) -> Tuple[bool, str, array]:
    """Validate a 1D board using worker threads partitioned across ship IDs."""
    if num_threads <= 1:
        return validate_board(board)

    empty_lengths = array("i", [0] * NUM_SHIPS)
    if len(board) != BOARD_CELLS:
        return False, f"expected {BOARD_CELLS} cells, got {len(board)}", empty_lengths

    occupied = 0
    for idx in range(BOARD_CELLS):
        val = board[idx]
        if val < 0 or val > NUM_SHIPS:
            return False, f"cell {idx} has out-of-range value {val}", empty_lengths
        if val > 0:
            occupied += 1
    if occupied != TOTAL_SHIP_CELLS:
        return False, f"expected {TOTAL_SHIP_CELLS} occupied cells, got {occupied}", empty_lengths

    workers = min(max(1, num_threads), NUM_SHIPS)
    all_ids = list(range(1, NUM_SHIPS + 1))
    chunks = [all_ids[i::workers] for i in range(workers)]

    counts = array("i", [0] * NUM_SHIPS)
    histogram: Dict[int, int] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_validate_ship_slice, board, chunk) for chunk in chunks]
        for fut in futures:
            ok, reason, partial = fut.result()
            if not ok:
                return False, reason, empty_lengths
            for ship_id, length in partial.items():
                counts[ship_id - 1] = length
                histogram[length] = histogram.get(length, 0) + 1

    if histogram != SHIP_COUNT_BY_LENGTH:
        return False, f"invalid ship length counts {histogram}", empty_lengths
    return True, "ok", counts


def validate_boards_batch(
    boards: Sequence[array],
    num_threads: int = 1,
) -> List[Tuple[bool, str, array]]:
    """Validate a batch of 1D boards across a thread pool."""
    if num_threads <= 1:
        return [validate_board(b) for b in boards]
    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        return list(pool.map(validate_board, boards))
