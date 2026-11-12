"""Player process managing private 1D board state and turn-based shot exchange."""

from array import array
import os
import random
import time
from typing import Optional
from mpi4py import MPI

from board import ENEMY_HIT, ENEMY_MISS, ENEMY_UNKNOWN, generate_random_board, load_board_file, new_board
from protocol import (
    ACK_ACCEPTED,
    BOARD_CELLS,
    CELL_HIT,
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
    TAG_RESULT,
    TAG_SHOT,
    TAG_START,
)


def _make_rng(rank: int, base_seed: Optional[int]) -> random.Random:
    if base_seed is not None:
        return random.Random(base_seed + rank * 7919)
    # Mix wall clock, process rank, and PID so concurrent ranks never share a seed.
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


def _pick_unshot(enemy_board: array, rng: random.Random) -> int:
    candidates = [idx for idx in range(BOARD_CELLS) if enemy_board[idx] == ENEMY_UNKNOWN]
    return rng.choice(candidates)


def run_player(
    comm: MPI.Comm,
    rank: int,
    base_seed: Optional[int] = None,
    board_dir: Optional[str] = None,
) -> None:
    rng = _make_rng(rank, base_seed)
    own_board = _submit_board(comm, rank, rng, board_dir)
    enemy_board = new_board(ENEMY_UNKNOWN)

    ctrl_buf = array("i", [0, 0, 0, 0])
    status = MPI.Status()
    comm.Recv([ctrl_buf, MPI.INT], source=REFEREE_RANK, tag=MPI.ANY_TAG, status=status)

    if status.Get_tag() == TAG_END:
        end_ack = array("i", [rank])
        comm.Send([end_ack, MPI.INT], dest=REFEREE_RANK, tag=TAG_END_ACK)
        return

    my_turn = ctrl_buf[0] == 1
    shot_buf = array("i", [0])

    while True:
        if my_turn:
            shot_buf[0] = _pick_unshot(enemy_board, rng)
            comm.Send([shot_buf, MPI.INT], dest=REFEREE_RANK, tag=TAG_SHOT)

        comm.Recv([ctrl_buf, MPI.INT], source=REFEREE_RANK, tag=MPI.ANY_TAG, status=status)
        tag = status.Get_tag()
        if tag == TAG_END:
            break

        if tag == TAG_RESULT:
            shooter, idx, code, _ = ctrl_buf
            if shooter == rank:
                if code == RES_MISS:
                    enemy_board[idx] = ENEMY_MISS
                elif code in (RES_HIT, RES_SUNK, RES_GAME_OVER):
                    enemy_board[idx] = ENEMY_HIT
                my_turn = False
            else:
                if code in (RES_HIT, RES_SUNK, RES_GAME_OVER) and 0 <= idx < BOARD_CELLS:
                    own_board[idx] = CELL_HIT
                my_turn = True

    end_ack = array("i", [rank])
    comm.Send([end_ack, MPI.INT], dest=REFEREE_RANK, tag=TAG_END_ACK)
