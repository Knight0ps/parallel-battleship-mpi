"""Player process managing private 1D board state and non-blocking shot I/O."""

from array import array
import os
import random
import time
from typing import Optional, Tuple
from mpi4py import MPI

from board import (
    ENEMY_HIT,
    ENEMY_MISS,
    ENEMY_UNKNOWN,
    format_board,
    generate_random_board,
    load_board_file,
    new_board,
    validate_board,
)
from protocol import (
    ACK_ACCEPTED,
    BOARD_CELLS,
    CELL_EMPTY,
    CELL_HIT,
    INVALID_RESULT_CODES,
    MAX_VIOLATIONS,
    NUM_SHIPS,
    REFEREE_RANK,
    RES_GAME_OVER,
    RES_HIT,
    RES_MISS,
    RES_SUNK,
    TAG_BOARD,
    TAG_BOARD_ACK,
    TAG_END,
    TAG_END_ACK,
    TAG_OBJECTION,
    TAG_PRINT_DONE,
    TAG_PRINT_REQ,
    TAG_RESULT,
    TAG_SHOT,
    cell_index,
    player_label,
)
from strategy import make_selector


def _make_rng(rank: int, base_seed: Optional[int]) -> random.Random:
    if base_seed is not None:
        return random.Random(base_seed + rank * 7919)
    seed = (int(time.time() * 1000) ^ (rank * 2654435761) ^ os.getpid()) & 0xFFFFFFFF
    return random.Random(seed)


def build_faulty_board(rng: random.Random, variant: int) -> array:
    """Construct an intentionally invalid 1D board for protocol verification."""
    b = generate_random_board(rng)
    if variant == 0:
        # Drop one occupied cell so total occupied count is 40 instead of 41.
        for idx in range(BOARD_CELLS):
            if b[idx] > 0:
                b[idx] = CELL_EMPTY
                break
    elif variant == 1:
        # Clear ship 12 (length 2) and place it diagonally.
        for idx in range(BOARD_CELLS):
            if b[idx] == NUM_SHIPS:
                b[idx] = CELL_EMPTY
        placed = 0
        for row in range(14):
            for col in range(14):
                i0 = cell_index(row, col)
                i1 = cell_index(row + 1, col + 1)
                if b[i0] == CELL_EMPTY and b[i1] == CELL_EMPTY:
                    b[i0] = NUM_SHIPS
                    b[i1] = NUM_SHIPS
                    placed = 2
                    break
            if placed == 2:
                break
    else:
        b[0] = NUM_SHIPS + 3
    return b


def verify_defender_shot(
    own_board: array,
    own_remaining: array,
    ships_afloat: int,
    idx: int,
) -> Tuple[int, int]:
    """Compute expected result code against private 1D board to cross-check referee."""
    val = own_board[idx]
    if val <= 0:
        return RES_MISS, ships_afloat

    slot = val - 1
    own_board[idx] = CELL_HIT
    own_remaining[slot] -= 1
    if own_remaining[slot] == 0:
        ships_afloat -= 1
        if ships_afloat == 0:
            return RES_GAME_OVER, 0
        return RES_SUNK, ships_afloat
    return RES_HIT, ships_afloat


def _submit_board(
    comm: MPI.Comm,
    rank: int,
    rng: random.Random,
    board_dir: Optional[str],
    fault_profile: Optional[str],
) -> Tuple[Optional[array], int]:
    ack_buf = array("i", [0])
    own_board = new_board()
    rejections = 0

    for attempt in range(MAX_VIOLATIONS):
        if fault_profile == "bad-boards":
            own_board = build_faulty_board(rng, attempt)
        elif fault_profile == "mixed" and attempt < 2:
            own_board = build_faulty_board(rng, attempt)
        elif board_dir and attempt == 0:
            candidate_path = os.path.join(board_dir, f"player_{rank}.txt")
            if os.path.isfile(candidate_path):
                own_board = load_board_file(candidate_path)
            else:
                own_board = generate_random_board(rng)
        else:
            own_board = generate_random_board(rng)

        comm.Send([own_board, MPI.INT], dest=REFEREE_RANK, tag=TAG_BOARD)
        comm.Recv([ack_buf, MPI.INT], source=REFEREE_RANK, tag=TAG_BOARD_ACK)
        if ack_buf[0] == ACK_ACCEPTED:
            return own_board, rejections
        rejections += 1

    return None, rejections


def _report_collectives(
    comm: MPI.Comm,
    rank: int,
    shots_fired: int,
    hits_landed: int,
    board_rejections: int,
    invalid_shots: int,
    ships_afloat: int,
) -> None:
    local_totals = array("i", [shots_fired, hits_landed, board_rejections, invalid_shots])
    comm.Reduce([local_totals, MPI.INT], None, op=MPI.SUM, root=REFEREE_RANK)
    local_row = array("i", [rank, shots_fired, hits_landed, ships_afloat])
    comm.Gather([local_row, MPI.INT], None, root=REFEREE_RANK)


def run_player(
    comm: MPI.Comm,
    rank: int,
    base_seed: Optional[int] = None,
    board_dir: Optional[str] = None,
    strategy_name: str = "hunt",
    fault_profile: Optional[str] = None,
) -> None:
    rng = _make_rng(rank, base_seed)
    own_board, board_rejections = _submit_board(comm, rank, rng, board_dir, fault_profile)
    enemy_board = new_board(ENEMY_UNKNOWN)
    selector = make_selector(strategy_name, rng)

    shots_fired = 0
    hits_landed = 0
    invalid_shots = 0

    ctrl_buf = array("i", [0, 0, 0, 0])
    status = MPI.Status()
    comm.Recv([ctrl_buf, MPI.INT], source=REFEREE_RANK, tag=MPI.ANY_TAG, status=status)

    if status.Get_tag() == TAG_END or own_board is None:
        end_ack = array("i", [rank])
        comm.Send([end_ack, MPI.INT], dest=REFEREE_RANK, tag=TAG_END_ACK)
        afloat_init = 0 if own_board is None else NUM_SHIPS
        _report_collectives(comm, rank, 0, 0, board_rejections, 0, afloat_init)
        return

    _, _, initial_lengths = validate_board(own_board)
    own_remaining = array("i", initial_lengths)
    own_ships_afloat = NUM_SHIPS

    my_turn = ctrl_buf[0] == 1
    shot_buf = array("i", [0])
    next_shot: Optional[int] = selector.select_shot(enemy_board) if my_turn else None
    speculative_next: Optional[int] = None
    shot_in_flight = False

    inject_active = fault_profile == "mixed"
    sent_out_of_turn = False
    sent_out_of_range = False
    sent_repeat = False
    first_valid_shot: Optional[int] = None

    while True:
        recv_req = comm.Irecv([ctrl_buf, MPI.INT], source=REFEREE_RANK, tag=MPI.ANY_TAG)
        send_req: Optional[MPI.Request] = None

        if inject_active and not my_turn and not shot_in_flight and not sent_out_of_turn:
            shot_buf[0] = 0
            send_req = comm.Isend([shot_buf, MPI.INT], dest=REFEREE_RANK, tag=TAG_SHOT)
            shot_in_flight = True
            sent_out_of_turn = True
        elif my_turn and not shot_in_flight:
            if inject_active and not sent_out_of_range:
                chosen: Optional[int] = BOARD_CELLS + 15
                sent_out_of_range = True
            elif inject_active and first_valid_shot is not None and not sent_repeat:
                chosen = first_valid_shot
                sent_repeat = True
            else:
                if next_shot is None:
                    next_shot = selector.select_shot(enemy_board)
                chosen = next_shot

            if chosen is not None:
                shot_buf[0] = chosen
                send_req = comm.Isend([shot_buf, MPI.INT], dest=REFEREE_RANK, tag=TAG_SHOT)
                shot_in_flight = True
                pending = chosen if 0 <= chosen < BOARD_CELLS else -1
                speculative_next = selector.select_shot(enemy_board, pending_idx=pending)
        elif not my_turn and next_shot is None:
            next_shot = selector.select_shot(enemy_board)

        if send_req is not None:
            send_req.Wait()
        recv_req.Wait(status)

        tag = status.Get_tag()
        if tag == TAG_END:
            break

        if tag == TAG_PRINT_REQ:
            turn_num = ctrl_buf[0]
            hdr = f"[Rank {rank} / Player {player_label(rank)}] Own board at turn {turn_num}:"
            print(format_board(own_board, hdr, is_enemy_view=False), flush=True)
            done_buf = array("i", [rank])
            comm.Send([done_buf, MPI.INT], dest=REFEREE_RANK, tag=TAG_PRINT_DONE)
            continue

        if tag == TAG_RESULT:
            shooter, idx, code, reported_afloat = ctrl_buf
            if code in INVALID_RESULT_CODES:
                if shooter == rank:
                    invalid_shots += 1
                    shot_in_flight = False
                    next_shot = None
                continue

            if shooter == rank:
                shot_in_flight = False
                shots_fired += 1
                if first_valid_shot is None:
                    first_valid_shot = idx
                if code == RES_MISS:
                    enemy_board[idx] = ENEMY_MISS
                    selector.on_result(idx, code)
                    next_shot = speculative_next
                else:
                    hits_landed += 1
                    enemy_board[idx] = ENEMY_HIT
                    selector.on_result(idx, code)
                    next_shot = None
                speculative_next = None
                my_turn = False
            else:
                if 0 <= idx < BOARD_CELLS:
                    expected_code, own_ships_afloat = verify_defender_shot(
                        own_board, own_remaining, own_ships_afloat, idx
                    )
                    if expected_code != code or own_ships_afloat != reported_afloat:
                        obj_pkt = array("i", [rank, idx, code, expected_code])
                        comm.Send([obj_pkt, MPI.INT], dest=REFEREE_RANK, tag=TAG_OBJECTION)
                my_turn = True

    end_ack = array("i", [rank])
    comm.Send([end_ack, MPI.INT], dest=REFEREE_RANK, tag=TAG_END_ACK)
    _report_collectives(
        comm,
        rank,
        shots_fired,
        hits_landed,
        board_rejections,
        invalid_shots,
        own_ships_afloat,
    )
