"""Central referee process (rank 0) coordinating match setup and shot resolution."""

from array import array
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
from mpi4py import MPI

from board import new_board, validate_board, validate_board_threaded
from protocol import (
    ACK_ACCEPTED,
    ACK_REJECTED,
    BOARD_CELLS,
    CELL_HIT,
    MAX_VIOLATIONS,
    NUM_SHIPS,
    RES_GAME_OVER,
    RES_HIT,
    RES_MISS,
    RES_OUT_OF_RANGE,
    RES_OUT_OF_TURN,
    RES_REPEAT_CELL,
    RES_SUNK,
    SHIP_NAME_BY_LENGTH,
    TAG_BOARD,
    TAG_BOARD_ACK,
    TAG_END,
    TAG_END_ACK,
    TAG_OBJECTION,
    TAG_PRINT_DONE,
    TAG_PRINT_REQ,
    TAG_RESULT,
    TAG_SHOT,
    TAG_START,
    cell_coords,
    match_id_for_rank,
    match_players,
)


@dataclass
class PlayerSlot:
    rank: int
    board: array = field(default_factory=new_board)
    targeted: array = field(default_factory=new_board)
    ship_lengths: array = field(default_factory=lambda: array("i", [0] * NUM_SHIPS))
    remaining: array = field(default_factory=lambda: array("i", [0] * NUM_SHIPS))
    ships_afloat: int = 0
    board_ready: bool = False
    disqualified: bool = False
    board_strikes: int = 0
    shot_strikes: int = 0
    shots_fired: int = 0
    hits_landed: int = 0


@dataclass
class MatchState:
    match_idx: int
    ranks: Tuple[int, int]
    banner: str
    slots: Dict[int, PlayerSlot]
    phase: str = "PLACEMENT"
    turn_rank: int = 0
    turn_number: int = 0
    winner_rank: int = 0
    end_acks: int = 0
    objections: int = 0


def build_match(match_idx: int) -> MatchState:
    r0, r1, banner = match_players(match_idx)
    slots = {r0: PlayerSlot(rank=r0), r1: PlayerSlot(rank=r1)}
    return MatchState(match_idx=match_idx, ranks=(r0, r1), banner=banner, slots=slots)


def _send_int(comm: MPI.Comm, value: int, dest: int, tag: int) -> None:
    buf = array("i", [value])
    comm.Send([buf, MPI.INT], dest=dest, tag=tag)


def _finish_match(comm: MPI.Comm, match: MatchState, winner_rank: int, quiet: bool) -> None:
    if match.phase == "ENDED":
        return
    match.phase = "ENDED"
    match.winner_rank = winner_rank
    for rank in match.ranks:
        _send_int(comm, winner_rank, dest=rank, tag=TAG_END)
    if not quiet:
        if winner_rank > 0:
            print(
                f"[Referee] Match {match.match_idx + 1} ({match.banner}) finished | "
                f"Winner: Rank {winner_rank} after {match.turn_number} turns",
                flush=True,
            )
        else:
            print(
                f"[Referee] Match {match.match_idx + 1} ({match.banner}) aborted | "
                "Both players disqualified during board validation",
                flush=True,
            )


def _maybe_advance_after_placement(comm: MPI.Comm, match: MatchState, quiet: bool) -> None:
    r0, r1 = match.ranks
    s0, s1 = match.slots[r0], match.slots[r1]
    if not ((s0.board_ready or s0.disqualified) and (s1.board_ready or s1.disqualified)):
        return

    if s0.disqualified and s1.disqualified:
        _finish_match(comm, match, winner_rank=0, quiet=quiet)
        return
    if s0.disqualified:
        _finish_match(comm, match, winner_rank=r1, quiet=quiet)
        return
    if s1.disqualified:
        _finish_match(comm, match, winner_rank=r0, quiet=quiet)
        return

    match.phase = "PLAY"
    match.turn_rank = r0
    _send_int(comm, 1, dest=r0, tag=TAG_START)
    _send_int(comm, 0, dest=r1, tag=TAG_START)


def _handle_board(
    comm: MPI.Comm,
    match: MatchState,
    sender: int,
    incoming: array,
    quiet: bool,
    validator_threads: int = 1,
) -> None:
    slot = match.slots[sender]
    if match.phase != "PLACEMENT" or slot.board_ready or slot.disqualified:
        return

    if validator_threads > 1:
        ok, reason, lengths = validate_board_threaded(incoming, validator_threads)
    else:
        ok, reason, lengths = validate_board(incoming)
    if ok:
        slot.board = array("i", incoming)
        slot.targeted = new_board()
        slot.ship_lengths = array("i", lengths)
        slot.remaining = array("i", lengths)
        slot.ships_afloat = NUM_SHIPS
        slot.board_ready = True
        _send_int(comm, ACK_ACCEPTED, dest=sender, tag=TAG_BOARD_ACK)
        _maybe_advance_after_placement(comm, match, quiet)
        return

    slot.board_strikes += 1
    _send_int(comm, ACK_REJECTED, dest=sender, tag=TAG_BOARD_ACK)
    if not quiet:
        print(
            f"[Referee] Match {match.match_idx + 1} ({match.banner}) | "
            f"Rank {sender} invalid board ({slot.board_strikes}/{MAX_VIOLATIONS}): {reason}",
            flush=True,
        )
    if slot.board_strikes >= MAX_VIOLATIONS:
        slot.disqualified = True
        _maybe_advance_after_placement(comm, match, quiet)


def evaluate_shot(match: MatchState, shooter: int, shot_idx: int) -> Tuple[int, str, int, bool]:
    """Validate and apply one shot against match state; returns (code, label, ships_left, forfeited)."""
    r0, r1 = match.ranks
    defender_rank = r1 if shooter == r0 else r0
    shooter_slot = match.slots[shooter]
    defender_slot = match.slots[defender_rank]

    if shooter != match.turn_rank:
        shooter_slot.shot_strikes += 1
        forfeited = shooter_slot.shot_strikes >= MAX_VIOLATIONS
        label = f"INVALID (out of turn {shooter_slot.shot_strikes}/{MAX_VIOLATIONS})"
        return RES_OUT_OF_TURN, label, defender_slot.ships_afloat, forfeited

    if not 0 <= shot_idx < BOARD_CELLS:
        shooter_slot.shot_strikes += 1
        forfeited = shooter_slot.shot_strikes >= MAX_VIOLATIONS
        label = f"INVALID (index out of range {shooter_slot.shot_strikes}/{MAX_VIOLATIONS})"
        return RES_OUT_OF_RANGE, label, defender_slot.ships_afloat, forfeited

    if defender_slot.targeted[shot_idx] != 0:
        shooter_slot.shot_strikes += 1
        forfeited = shooter_slot.shot_strikes >= MAX_VIOLATIONS
        label = f"INVALID (duplicate cell {shooter_slot.shot_strikes}/{MAX_VIOLATIONS})"
        return RES_REPEAT_CELL, label, defender_slot.ships_afloat, forfeited

    defender_slot.targeted[shot_idx] = 1
    match.turn_number += 1
    shooter_slot.shots_fired += 1
    cell_val = defender_slot.board[shot_idx]

    if cell_val == 0:
        match.turn_rank = defender_rank
        return RES_MISS, "MISS", defender_slot.ships_afloat, False

    ship_slot = cell_val - 1
    defender_slot.board[shot_idx] = CELL_HIT
    defender_slot.remaining[ship_slot] -= 1
    shooter_slot.hits_landed += 1

    if defender_slot.remaining[ship_slot] == 0:
        defender_slot.ships_afloat -= 1
        sunk_name = SHIP_NAME_BY_LENGTH[defender_slot.ship_lengths[ship_slot]]
        if defender_slot.ships_afloat == 0:
            return RES_GAME_OVER, f"HIT, {sunk_name} sunk", 0, False
        match.turn_rank = defender_rank
        return RES_SUNK, f"HIT, {sunk_name} sunk", defender_slot.ships_afloat, False

    match.turn_rank = defender_rank
    return RES_HIT, "HIT", defender_slot.ships_afloat, False


def _request_board_snapshots(comm: MPI.Comm, match: MatchState) -> None:
    """Grant an exclusive stdout token to each player in rank order to prevent interleaved lines."""
    ack_buf = array("i", [0])
    for p_rank in match.ranks:
        _send_int(comm, match.turn_number, dest=p_rank, tag=TAG_PRINT_REQ)
        comm.Recv([ack_buf, MPI.INT], source=p_rank, tag=TAG_PRINT_DONE)


def _handle_shot(
    comm: MPI.Comm,
    match: MatchState,
    shooter: int,
    shot_idx: int,
    quiet: bool,
    print_interval: int,
) -> None:
    if match.phase != "PLAY":
        return

    r0, r1 = match.ranks
    opponent_rank = r1 if shooter == r0 else r0
    prev_turn = match.turn_number
    code, outcome, afloat, forfeited = evaluate_shot(match, shooter, shot_idx)

    if not quiet:
        if 0 <= shot_idx < BOARD_CELLS:
            row, col = cell_coords(shot_idx)
            coord = f"({row},{col})"
        else:
            coord = f"({shot_idx})"
        print(
            f"[Referee] Match {match.match_idx + 1} ({match.banner}) | "
            f"Turn {match.turn_number} | Rank {shooter} -> {coord:<7} : {outcome}",
            flush=True,
        )

    res_pkt = array("i", [shooter, shot_idx, code, afloat])
    for rank in match.ranks:
        comm.Send([res_pkt, MPI.INT], dest=rank, tag=TAG_RESULT)

    if code == RES_GAME_OVER:
        _finish_match(comm, match, winner_rank=shooter, quiet=quiet)
    elif forfeited:
        _finish_match(comm, match, winner_rank=opponent_rank, quiet=quiet)
    elif (
        not quiet
        and print_interval > 0
        and match.turn_number > prev_turn
        and match.turn_number % print_interval == 0
    ):
        _request_board_snapshots(comm, match)


def _handle_objection(match: MatchState, pkt: array, quiet: bool) -> None:
    defender_rank, idx, ref_code, expected_code = pkt[0], pkt[1], pkt[2], pkt[3]
    match.objections += 1
    if not quiet:
        coord = f"{cell_coords(idx)}" if 0 <= idx < BOARD_CELLS else f"({idx})"
        print(
            f"[Referee] Match {match.match_idx + 1} ({match.banner}) | "
            f"OBJECTION from Rank {defender_rank} at {coord}: "
            f"referee={ref_code}, defender={expected_code}",
            flush=True,
        )


def _collect_statistics(comm: MPI.Comm) -> Tuple[array, array]:
    """Aggregate global totals and per-rank metrics via MPI_Reduce and MPI_Gather."""
    world_size = comm.Get_size()
    local_totals = array("i", [0, 0, 0, 0])
    global_totals = array("i", [0, 0, 0, 0])
    comm.Reduce([local_totals, MPI.INT], [global_totals, MPI.INT], op=MPI.SUM, root=0)

    local_row = array("i", [0, 0, 0, 0])
    gathered = array("i", [0] * (4 * world_size))
    comm.Gather([local_row, MPI.INT], [gathered, MPI.INT], root=0)
    return global_totals, gathered


def _print_summary(
    matches: List[MatchState],
    global_totals: array,
    gathered: array,
    world_size: int,
    elapsed: float,
) -> None:
    print("\n[Referee] Match Summary", flush=True)
    for match in matches:
        r0, r1 = match.ranks
        s0, s1 = match.slots[r0], match.slots[r1]
        winner_text = f"Rank {match.winner_rank}" if match.winner_rank > 0 else "None (disqualified)"
        print(
            f"  Match {match.match_idx + 1} ({match.banner}) | Winner: {winner_text} | "
            f"Turns: {match.turn_number} | "
            f"Rank {r0}: {s0.hits_landed}/{s0.shots_fired} hits | "
            f"Rank {r1}: {s1.hits_landed}/{s1.shots_fired} hits",
            flush=True,
        )

    total_shots, total_hits, bad_boards, bad_shots = global_totals
    hit_rate = (100.0 * total_hits / total_shots) if total_shots > 0 else 0.0
    print(
        f"[Referee] Collective Stats | Total shots: {total_shots} | "
        f"Total hits: {total_hits} ({hit_rate:.1f}%) | "
        f"Rejected boards: {bad_boards} | Invalid shots: {bad_shots}",
        flush=True,
    )
    for r in range(1, world_size):
        base = 4 * r
        p_rank, shots, hits, afloat = gathered[base], gathered[base + 1], gathered[base + 2], gathered[base + 3]
        acc = (100.0 * hits / shots) if shots > 0 else 0.0
        print(
            f"  Rank {p_rank} -> shots: {shots:3d}, hits: {hits:2d} ({acc:5.1f}%), ships afloat: {afloat:2d}",
            flush=True,
        )
    print(f"[Referee] Elapsed wall time: {elapsed:.6f} s", flush=True)


def run_referee(
    comm: MPI.Comm,
    num_matches: int = 2,
    quiet: bool = False,
    print_interval: int = 20,
    validator_threads: int = 1,
) -> float:
    start_time = MPI.Wtime()
    matches = [build_match(idx) for idx in range(num_matches)]
    expected_acks = 2 * num_matches
    total_acks = 0
    max_player_rank = 2 * num_matches

    rx_buf = array("i", [0] * BOARD_CELLS)
    status = MPI.Status()

    while total_acks < expected_acks:
        comm.Recv([rx_buf, MPI.INT], source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status)
        sender = status.Get_source()
        tag = status.Get_tag()
        if not 1 <= sender <= max_player_rank:
            continue

        match = matches[match_id_for_rank(sender)]
        if tag == TAG_BOARD:
            _handle_board(comm, match, sender, rx_buf, quiet, validator_threads)
        elif tag == TAG_SHOT:
            _handle_shot(comm, match, sender, rx_buf[0], quiet, print_interval)
        elif tag == TAG_OBJECTION:
            _handle_objection(match, rx_buf, quiet)
        elif tag == TAG_END_ACK:
            match.end_acks += 1
            total_acks += 1

    global_totals, gathered = _collect_statistics(comm)
    elapsed = MPI.Wtime() - start_time
    if not quiet:
        _print_summary(matches, global_totals, gathered, comm.Get_size(), elapsed)
    return elapsed
