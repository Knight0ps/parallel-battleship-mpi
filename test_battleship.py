"""Unit tests for 1D indexing, ship placement, and board validation."""

from array import array
import os
import random
import tempfile
import unittest

from board import generate_random_board, load_board_file, new_board, validate_board
from protocol import BOARD_CELLS, BOARD_SIDE, TOTAL_SHIP_CELLS, cell_coords, cell_index


def build_reference_board() -> array:
    """Construct a deterministic valid 1D board placing one ship per row."""
    b = new_board()
    lengths = (6, 5, 5, 4, 4, 3, 3, 3, 2, 2, 2, 2)
    for ship_id, length in enumerate(lengths, start=1):
        row = ship_id - 1
        for col in range(length):
            b[cell_index(row, col)] = ship_id
    return b


class BoardAndIndexingTests(unittest.TestCase):
    def test_1d_index_round_trip(self) -> None:
        for row in range(BOARD_SIDE):
            for col in range(BOARD_SIDE):
                idx = cell_index(row, col)
                self.assertEqual((row, col), cell_coords(idx))
        self.assertEqual(0, cell_index(0, 0))
        self.assertEqual(224, cell_index(14, 14))

    def test_index_bounds_errors(self) -> None:
        with self.assertRaises(ValueError):
            cell_index(-1, 0)
        with self.assertRaises(ValueError):
            cell_index(0, 15)
        with self.assertRaises(ValueError):
            cell_coords(225)

    def test_random_placement_passes_validation_across_seeds(self) -> None:
        for seed in range(50):
            b = generate_random_board(random.Random(seed))
            ok, reason, lengths = validate_board(b)
            self.assertTrue(ok, msg=f"seed {seed} failed: {reason}")
            self.assertEqual(TOTAL_SHIP_CELLS, sum(lengths))

    def test_load_board_file_ignores_comments(self) -> None:
        ref = build_reference_board()
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tmp:
            path = tmp.name
            tmp.write("# sample 15x15 flat board\n")
            for row in range(BOARD_SIDE):
                vals = [str(ref[cell_index(row, c)]) for c in range(BOARD_SIDE)]
                tmp.write(" ".join(vals) + "\n")
        try:
            loaded = load_board_file(path)
            self.assertEqual(ref, loaded)
            ok, _, _ = validate_board(loaded)
            self.assertTrue(ok)
        finally:
            os.unlink(path)

    def test_rejects_out_of_range_cell_values(self) -> None:
        b = build_reference_board()
        b[220] = -1
        ok, reason, _ = validate_board(b)
        self.assertFalse(ok)
        self.assertIn("out-of-range", reason)

    def test_rejects_wrong_occupied_cell_total(self) -> None:
        b = build_reference_board()
        b[cell_index(0, 6)] = 1  # extends Carrier from 6 to 7 cells (42 total)
        ok, reason, _ = validate_board(b)
        self.assertFalse(ok)
        self.assertIn("occupied cells", reason)

    def test_rejects_diagonal_ship(self) -> None:
        b = build_reference_board()
        # Move Patrol boat #12 (row 11, cols 0..1) onto a diagonal (11,0) and (12,1)
        b[cell_index(11, 1)] = 0
        b[cell_index(12, 1)] = 12
        ok, reason, _ = validate_board(b)
        self.assertFalse(ok)
        self.assertIn("straight line", reason)

    def test_rejects_gapped_horizontal_ship(self) -> None:
        b = build_reference_board()
        # Introduce a 1-cell gap in Patrol boat #12: (11,0) and (11,2)
        b[cell_index(11, 1)] = 0
        b[cell_index(11, 2)] = 12
        ok, reason, _ = validate_board(b)
        self.assertFalse(ok)
        self.assertIn("straight line", reason)

    def test_rejects_row_wrapped_1d_ship(self) -> None:
        b = build_reference_board()
        # Clear Patrol boat #12 and place it across indices 14 (row 0, col 14) and 15 (row 1, col 0)
        b[cell_index(11, 0)] = 0
        b[cell_index(11, 1)] = 0
        # Shift Ship 2 (row 1, cols 0..4) right to cols 2..6 so index 15 is free
        for c in range(5):
            b[cell_index(1, c)] = 0
        for c in range(2, 7):
            b[cell_index(1, c)] = 2
        b[14] = 12
        b[15] = 12
        self.assertEqual(BOARD_CELLS, len(b))
        ok, reason, _ = validate_board(b)
        self.assertFalse(ok)
        self.assertIn("straight line", reason)

    def test_rejects_wrong_ship_length_distribution(self) -> None:
        b = build_reference_board()
        # Keep total cells at 41 while breaking fleet counts (0x6, 4x5 instead of 1x6, 2x5)
        b[cell_index(0, 5)] = 0
        b[cell_index(0, 4)] = 0
        b[cell_index(3, 4)] = 4
        b[cell_index(4, 4)] = 5
        ok, reason, _ = validate_board(b)
        self.assertFalse(ok)
        self.assertIn("length counts", reason)


if __name__ == "__main__":
    unittest.main()
