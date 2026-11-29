"""Entry point for distributed MPI Battleship."""

import argparse
import sys
from mpi4py import MPI

from player import run_player
from protocol import REFEREE_RANK
from referee import run_referee


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MPI Battleship with central referee.")
    parser.add_argument("--seed", type=int, default=None, help="Base PRNG seed for reproducible runs.")
    parser.add_argument("--board-dir", type=str, default=None, help="Directory with player_<rank>.txt boards.")
    parser.add_argument(
        "--strategy",
        choices=("hunt", "random"),
        default="hunt",
        help="Player target selection policy.",
    )
    parser.add_argument(
        "--print-interval",
        type=int,
        default=20,
        help="Turns between serialized player board snapshots (0 disables snapshots).",
    )
    parser.add_argument(
        "--fault-player",
        type=int,
        default=None,
        help="Player rank configured to inject malformed boards and illegal moves.",
    )
    parser.add_argument(
        "--fault-profile",
        choices=("mixed", "bad-boards"),
        default="mixed",
        help="Fault injection pattern for --fault-player.",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress per-turn referee output.")
    return parser.parse_args()


def main() -> int:
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if size != 5:
        if rank == REFEREE_RANK:
            sys.stderr.write(
                f"Error: expected 5 MPI processes (1 referee + 4 players across 2 matches), got {size}.\n"
            )
        return 1

    args = parse_args()
    if rank == REFEREE_RANK:
        run_referee(comm, num_matches=2, quiet=args.quiet, print_interval=args.print_interval)
    else:
        profile = args.fault_profile if args.fault_player == rank else None
        run_player(
            comm,
            rank,
            base_seed=args.seed,
            board_dir=args.board_dir,
            strategy_name=args.strategy,
            fault_profile=profile,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
