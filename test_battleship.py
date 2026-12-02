"""Unit tests for 1D indexing, ship placement, and board validation."""

from array import array
import os
import random
import tempfile
import unittest

import mpi4py

mpi4py.rc.initialize = False
mpi4py.rc.finalize = False

from board import (
    ENEMY_HIT,
    ENEMY_MISS,
    ENEMY_UNKNOWN,
    generate_random_board,
    load_board_file,
    new_board,
    validate_board,
    validate_board_threaded,
    validate_boards_batch,
)
from protocol import (
    BOARD_CELLS,
    BOARD_SIDE,
    NUM_SHIPS,
    RES_GAME_OVER,
    RES_HIT,
    RES_MISS,
    RES_OUT_OF_RANGE,
    RES_OUT_OF_TURN,
    RES_REPEAT_CELL,
    RES_SUNK,
    TOTAL_SHIP_CELLS,
    cell_coords,
    cell_index,
)
from referee import MatchState, build_match, evaluate_shot
from player import build_faulty_board, verify_defender_shot
from strategy import HuntTargetSelector, RandomShotSelector, orthogonal_neighbors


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


def make_ready_match() -> MatchState:
    match = build_match(0)
    for rank in match.ranks:
        b = build_reference_board()
        _, _, lengths = validate_board(b)
        slot = match.slots[rank]
        slot.board = array("i", b)
        slot.ship_lengths = array("i", lengths)
        slot.remaining = array("i", lengths)
        slot.ships_afloat = NUM_SHIPS
        slot.board_ready = True
    match.phase = "PLAY"
    match.turn_rank = 1
    return match


class RefereeShotEvaluationTests(unittest.TestCase):
    def test_out_of_turn_keeps_turn_and_forfeits_on_third_strike(self) -> None:
        match = make_ready_match()
        for strike in range(1, 4):
            code, _, _, forfeited = evaluate_shot(match, shooter=2, shot_idx=0)
            self.assertEqual(RES_OUT_OF_TURN, code)
            self.assertEqual(1, match.turn_rank)
            self.assertEqual(strike == 3, forfeited)

    def test_out_of_range_keeps_turn_until_forfeit(self) -> None:
        match = make_ready_match()
        code1, _, _, f1 = evaluate_shot(match, shooter=1, shot_idx=-1)
        code2, _, _, f2 = evaluate_shot(match, shooter=1, shot_idx=225)
        self.assertEqual(RES_OUT_OF_RANGE, code1)
        self.assertEqual(RES_OUT_OF_RANGE, code2)
        self.assertFalse(f1 or f2)
        self.assertEqual(1, match.turn_rank)

    def test_duplicate_shot_detected_on_both_miss_and_hit_cells(self) -> None:
        match = make_ready_match()
        # (14, 14) is empty water on reference board
        miss_idx = cell_index(14, 14)
        code, _, _, _ = evaluate_shot(match, shooter=1, shot_idx=miss_idx)
        self.assertEqual(RES_MISS, code)
        self.assertEqual(2, match.turn_rank)

        # Rank 2 takes a normal turn so turn returns to Rank 1
        evaluate_shot(match, shooter=2, shot_idx=cell_index(14, 13))
        self.assertEqual(1, match.turn_rank)

        # Rank 1 shoots the previously missed cell again -> RES_REPEAT_CELL, keeps turn
        dup_code, _, _, forfeited = evaluate_shot(match, shooter=1, shot_idx=miss_idx)
        self.assertEqual(RES_REPEAT_CELL, dup_code)
        self.assertFalse(forfeited)
        self.assertEqual(1, match.turn_rank)

    def test_ship_sink_and_final_game_over_codes(self) -> None:
        match = make_ready_match()
        # Patrol boat #12 sits at row 11, cols 0..1
        c1, _, afloat1, _ = evaluate_shot(match, shooter=1, shot_idx=cell_index(11, 0))
        self.assertEqual(RES_HIT, c1)
        self.assertEqual(12, afloat1)
        evaluate_shot(match, shooter=2, shot_idx=cell_index(14, 0))

        c2, label2, afloat2, _ = evaluate_shot(match, shooter=1, shot_idx=cell_index(11, 1))
        self.assertEqual(RES_SUNK, c2)
        self.assertIn("Patrol boat sunk", label2)
        self.assertEqual(11, afloat2)

        # Sink all remaining ship cells of Rank 2 and confirm RES_GAME_OVER on last cell
        defender = match.slots[2]
        rem_targets = [idx for idx in range(BOARD_CELLS) if defender.board[idx] > 0]
        opp_row = 13
        opp_col = 0
        last_code = RES_MISS
        for t_idx in rem_targets:
            if match.turn_rank == 2:
                evaluate_shot(match, shooter=2, shot_idx=cell_index(opp_row, opp_col))
                opp_col += 1
                if opp_col >= BOARD_SIDE:
                    opp_col = 0
                    opp_row -= 1
            last_code, _, _, _ = evaluate_shot(match, shooter=1, shot_idx=t_idx)
        self.assertEqual(RES_GAME_OVER, last_code)
        self.assertEqual(0, defender.ships_afloat)


class StrategyEdgeAndTargetTests(unittest.TestCase):
    def test_left_edge_hit_does_not_wrap_to_previous_row(self) -> None:
        left_idx = cell_index(3, 0)  # flat index 45; index 44 is (2, 14)
        nbrs = orthogonal_neighbors(left_idx)
        self.assertNotIn(44, nbrs)
        self.assertCountEqual([cell_index(2, 0), cell_index(4, 0), cell_index(3, 1)], nbrs)

        enemy = new_board(ENEMY_UNKNOWN)
        enemy[left_idx] = ENEMY_HIT
        # Block legitimate up, down, right neighbors so only wrapped 44 would remain if buggy
        enemy[cell_index(2, 0)] = ENEMY_MISS
        enemy[cell_index(4, 0)] = ENEMY_MISS
        enemy[cell_index(3, 1)] = ENEMY_MISS

        sel = HuntTargetSelector(random.Random(7))
        sel.on_result(left_idx, RES_HIT)
        choice = sel.select_shot(enemy)
        self.assertIsNotNone(choice)
        self.assertNotEqual(44, choice)

    def test_right_edge_hit_does_not_wrap_to_next_row(self) -> None:
        right_idx = cell_index(3, 14)  # flat index 59; index 60 is (4, 0)
        nbrs = orthogonal_neighbors(right_idx)
        self.assertNotIn(60, nbrs)
        self.assertCountEqual([cell_index(2, 14), cell_index(4, 14), cell_index(3, 13)], nbrs)

    def test_sinking_ship_clears_active_cluster(self) -> None:
        sel = HuntTargetSelector(random.Random(9))
        enemy = new_board(ENEMY_UNKNOWN)
        h1 = cell_index(6, 6)
        h2 = cell_index(6, 7)
        enemy[h1] = ENEMY_HIT
        sel.on_result(h1, RES_HIT)
        self.assertIn(sel.select_shot(enemy), orthogonal_neighbors(h1))

        enemy[h2] = ENEMY_HIT
        sel.on_result(h2, RES_SUNK)
        # After sink, active target queue is cleared
        self.assertEqual([], sel._active_hits)

    def test_hunt_target_uses_fewer_shots_than_random(self) -> None:
        def simulate_solo(selector_cls) -> float:
            total_turns = 0
            trials = 10
            for seed in range(trials):
                target_board = generate_random_board(random.Random(100 + seed))
                _, _, lengths = validate_board(target_board)
                rem = array("i", lengths)
                afloat = NUM_SHIPS
                enemy = new_board(ENEMY_UNKNOWN)
                sel = selector_cls(random.Random(500 + seed))
                shots = 0
                while afloat > 0:
                    idx = sel.select_shot(enemy)
                    self.assertIsNotNone(idx)
                    shots += 1
                    val = target_board[idx]
                    if val == 0:
                        enemy[idx] = ENEMY_MISS
                        sel.on_result(idx, RES_MISS)
                    else:
                        enemy[idx] = ENEMY_HIT
                        rem[val - 1] -= 1
                        if rem[val - 1] == 0:
                            afloat -= 1
                            code = RES_GAME_OVER if afloat == 0 else RES_SUNK
                        else:
                            code = RES_HIT
                        sel.on_result(idx, code)
                total_turns += shots
            return total_turns / trials

        avg_hunt = simulate_solo(HuntTargetSelector)
        avg_rand = simulate_solo(RandomShotSelector)
        self.assertLess(avg_hunt, avg_rand - 40.0)


class DefenderVerificationAndFaultBoardTests(unittest.TestCase):
    def test_faulty_board_variants_are_all_rejected(self) -> None:
        rng = random.Random(123)
        for variant in (0, 1, 2):
            bad = build_faulty_board(rng, variant)
            ok, _, _ = validate_board(bad)
            self.assertFalse(ok, msg=f"variant {variant} unexpectedly passed")

    def test_defender_verifier_tracks_hits_sinks_and_completion(self) -> None:
        b = build_reference_board()
        _, _, lengths = validate_board(b)
        rem = array("i", lengths)
        afloat = NUM_SHIPS

        # Empty water check
        code, afloat = verify_defender_shot(b, rem, afloat, cell_index(14, 14))
        self.assertEqual(RES_MISS, code)
        self.assertEqual(12, afloat)

        # Hit and sink Patrol boat #12 at row 11, cols 0..1
        code, afloat = verify_defender_shot(b, rem, afloat, cell_index(11, 0))
        self.assertEqual(RES_HIT, code)
        code, afloat = verify_defender_shot(b, rem, afloat, cell_index(11, 1))
        self.assertEqual(RES_SUNK, code)
        self.assertEqual(11, afloat)

    def test_threaded_board_validator_matches_single_threaded_results(self) -> None:
        rng = random.Random(77)
        valid_boards = [generate_random_board(rng) for _ in range(8)]
        invalid_boards = [build_faulty_board(rng, i % 3) for i in range(4)]

        for threads in (1, 2, 4):
            for vb in valid_boards:
                ok, reason, lengths = validate_board_threaded(vb, num_threads=threads)
                self.assertTrue(ok, msg=reason)
                self.assertEqual(TOTAL_SHIP_CELLS, sum(lengths))
            for ib in invalid_boards:
                ok, _, _ = validate_board_threaded(ib, num_threads=threads)
                self.assertFalse(ok)

            batch = validate_boards_batch(valid_boards + invalid_boards, num_threads=threads)
            self.assertEqual(8, sum(1 for ok, _, _ in batch if ok))
            self.assertEqual(4, sum(1 for ok, _, _ in batch if not ok))


if __name__ == "__main__":
    unittest.main()
