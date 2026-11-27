"""Player process managing private 1D board state and non-blocking shot I/O."""

from array import array
import os
import random
import time
from typing import Optional
from mpi4py import MPI

from board import (
    ENEMY_HIT,
    ENEMY_MISS,
    ENEMY_UNKNOWN,
    format_board,
    generate_random_board,
    load_board_file,
    new_board,
)
from protocol import (
    ACK_ACCEPTED,
    BOARD_CELLS,
    CELL_HIT,
    INVALID_RESULT_CODES,
    MAX_VIOLATIONS,
    REFEREE_RANK,
    RES_GAME_OVER,
    RES_HIT,
    RES_MISS,
    RES_SUNK,
    TAG_BOARD,
    TAG_BOARD_ACK,
    TAG_END,
    TAG_END_ACK,
    TAG_PRINT_DONE,
    TAG_PRINT_REQ,
    TAG_RESULT,
    TAG_SHOT,
    player_label,
)
from strategy import make_selector


def _make_rng(rank: int, base_seed: Optional[int]) -> random.Random:
    if base_seed is not None:
        return random.Random(base_seed + rank * 7919)
    seed = (int(time.time() * 1000) ^ (rank * 2654435761) ^ os.getpid()) & 0xFFFFFFFF
    return random.Random(seed)


def _submit_board(
    comm: MPI.Comm,
    rank: int,
    rng: random.Random,
    board_dir: Optional[str],
) -> Optional[array]:
    ack_buf = array("i", [0])
    own_board = new_board()

    for attempt in range(MAX_VIOLATIONS):
        if board_dir and attempt == 0:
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
            return own_board

    return None


def run_player(
    comm: MPI.Comm,
    rank: int,
    base_seed: Optional[int] = None,
    board_dir: Optional[str] = None,
    strategy_name: str = "hunt",
) -> None:
    rng = _make_rng(rank, base_seed)
    own_board = _submit_board(comm, rank, rng, board_dir)
    enemy_board = new_board(ENEMY_UNKNOWN)
    selector = make_selector(strategy_name, rng)

    ctrl_buf = array("i", [0, 0, 0, 0])
    status = MPI.Status()
    comm.Recv([ctrl_buf, MPI.INT], source=REFEREE_RANK, tag=MPI.ANY_TAG, status=status)

    if status.Get_tag() == TAG_END or own_board is None:
        end_ack = array("i", [rank])
        comm.Send([end_ack, MPI.INT], dest=REFEREE_RANK, tag=TAG_END_ACK)
        return

    my_turn = ctrl_buf[0] == 1
    shot_buf = array("i", [0])
    next_shot: Optional[int] = selector.select_shot(enemy_board) if my_turn else None
    speculative_next: Optional[int] = None
    shot_in_flight = False

    while True:
        # Post non-blocking receive prior to Isend so incoming replies never stall.
        recv_req = comm.Irecv([ctrl_buf, MPI.INT], source=REFEREE_RANK, tag=MPI.ANY_TAG)
        send_req: Optional[MPI.Request] = None

        if my_turn and not shot_in_flight:
            if next_shot is None:
                next_shot = selector.select_shot(enemy_board)
            if next_shot is not None:
                shot_buf[0] = next_shot
                send_req = comm.Isend([shot_buf, MPI.INT], dest=REFEREE_RANK, tag=TAG_SHOT)
                shot_in_flight = True
                # Overlap communication latency with speculative next-shot selection.
                speculative_next = selector.select_shot(enemy_board, pending_idx=shot_buf[0])
        elif not my_turn and next_shot is None:
            # Overlap defender wait window with next-turn target calculation.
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
            shooter, idx, code, _ = ctrl_buf
            if code in INVALID_RESULT_CODES:
                if shooter == rank:
                    shot_in_flight = False
                    next_shot = None
                continue

            if shooter == rank:
                shot_in_flight = False
                if code == RES_MISS:
                    enemy_board[idx] = ENEMY_MISS
                    selector.on_result(idx, code)
                    next_shot = speculative_next
                else:
                    enemy_board[idx] = ENEMY_HIT
                    selector.on_result(idx, code)
                    next_shot = None
                speculative_next = None
                my_turn = False
            else:
                if code in (RES_HIT, RES_SUNK, RES_GAME_OVER) and 0 <= idx < BOARD_CELLS:
                    own_board[idx] = CELL_HIT
                my_turn = True

    end_ack = array("i", [rank])
    comm.Send([end_ack, MPI.INT], dest=REFEREE_RANK, tag=TAG_END_ACK)
