"""Entry point for distributed MPI Battleship."""

import argparse
import sys
from mpi4py import MPI

from player import run_player
from protocol import REFEREE_RANK
from referee import run_referee


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MPI Battleship with central referee.")
    parser.add_argument(
        "--matches",
        type=int,
        default=2,
        help="Number of concurrent matches managed by rank 0 (requires 2*matches + 1 MPI ranks).",
    )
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
        "--validator-threads",
        type=int,
        default=1,
        help="Worker threads used by referee board validation.",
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
    args = parse_args()

    if args.matches < 1:
        if rank == REFEREE_RANK:
            sys.stderr.write("Error: --matches must be at least 1.\n")
        return 1

    expected_size = 2 * args.matches + 1
    if size != expected_size:
        if rank == REFEREE_RANK:
            sys.stderr.write(
                f"Error: expected {expected_size} MPI processes "
                f"(1 referee + {2 * args.matches} players for {args.matches} match(es)), got {size}.\n"
            )
        return 1

    if rank == REFEREE_RANK:
        run_referee(
            comm,
            num_matches=args.matches,
            quiet=args.quiet,
            print_interval=args.print_interval,
            validator_threads=args.validator_threads,
        )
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
