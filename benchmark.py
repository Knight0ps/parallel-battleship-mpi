"""Timing harness for multi-match MPI runs, rank topology checks, and threaded board validation."""

import argparse
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from typing import List

from board import generate_random_board, validate_boards_batch


def _run_topology() -> int:
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    host = MPI.Get_processor_name()
    entries = comm.gather((rank, host), root=0)
    if rank == 0 and entries is not None:
        print("MPI Rank Topology:")
        for r, h in sorted(entries):
            role = "Referee" if r == 0 else f"Player {chr(ord('A') + r - 1)} (Match {(r - 1) // 2 + 1})"
            print(f"  Rank {r} -> {h:<20} [{role}]")
    return 0


def _parse_elapsed(stdout: str) -> float:
    for line in reversed(stdout.splitlines()):
        if "Elapsed wall time:" in line:
            parts = line.strip().split()
            return float(parts[-2])
    raise RuntimeError(f"Could not locate elapsed wall time in output:\n{stdout}")


def _run_match_benchmarks(args: argparse.Namespace) -> int:
    mpirun_bin = args.mpirun or shutil.which("mpirun")
    if not mpirun_bin:
        sys.stderr.write("Error: mpirun not found in PATH.\n")
        return 1

    script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "battleship.py")
    match_counts = [int(x) for x in args.match_counts.split(",") if x.strip()]
    print(f"MPI Match Scaling ({args.trials} trials per configuration, strategy={args.strategy})")
    print(f"{'Matches':>7} | {'Procs':>5} | {'Mean (s)':>10} | {'Min (s)':>10} | {'Max (s)':>10}")
    print("-" * 54)

    for m_count in match_counts:
        procs = 2 * m_count + 1
        samples: List[float] = []
        for trial in range(args.trials):
            cmd = [mpirun_bin, "--oversubscribe"]
            if args.hostfile:
                cmd.extend(["--hostfile", args.hostfile])
            if args.rankfile and m_count == 2:
                cmd.extend(["--map-by", f"rankfile:file={args.rankfile}"])
            elif args.hostfile:
                cmd.extend(["--map-by", "node"])
            cmd.extend(
                [
                    "-np",
                    str(procs),
                    sys.executable,
                    script_path,
                    "--matches",
                    str(m_count),
                    "--strategy",
                    args.strategy,
                    "--print-interval",
                    "0",
                    "--seed",
                    str(1000 + trial * 37),
                ]
            )
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                sys.stderr.write(f"Run failed (exit {proc.returncode}): {' '.join(cmd)}\n{proc.stderr}\n")
                return proc.returncode
            samples.append(_parse_elapsed(proc.stdout))

        mean_s = statistics.mean(samples)
        print(f"{m_count:7d} | {procs:5d} | {mean_s:10.6f} | {min(samples):10.6f} | {max(samples):10.6f}")
    return 0


def _run_validator_benchmarks(board_count: int) -> int:
    rng = random.Random(2026)
    boards = [generate_random_board(rng) for _ in range(board_count)]
    print(f"Threaded Board Validation ({board_count} 1D boards)")
    print(f"{'Threads':>7} | {'Elapsed (s)':>12} | {'Boards/sec':>12}")
    print("-" * 38)

    for threads in (1, 2, 4):
        t0 = time.perf_counter()
        results = validate_boards_batch(boards, num_threads=threads)
        elapsed = time.perf_counter() - t0
        if not all(ok for ok, _, _ in results):
            sys.stderr.write("Unexpected invalid board during benchmark.\n")
            return 1
        rate = board_count / elapsed if elapsed > 0 else 0.0
        print(f"{threads:7d} | {elapsed:12.6f} | {rate:12.1f}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MPI Battleship timing and topology runner.")
    parser.add_argument(
        "--mode",
        choices=("matches", "validator", "topology"),
        default="matches",
        help="Benchmark or verification mode to run.",
    )
    parser.add_argument("--trials", type=int, default=5, help="Trials per match count.")
    parser.add_argument("--match-counts", type=str, default="1,2,4", help="Comma-separated match counts.")
    parser.add_argument("--strategy", choices=("hunt", "random"), default="hunt")
    parser.add_argument("--boards", type=int, default=2000, help="Board batch size for validator mode.")
    parser.add_argument("--mpirun", type=str, default=None, help="Explicit path to mpirun binary.")
    parser.add_argument("--hostfile", type=str, default=None, help="Optional Open MPI hostfile.")
    parser.add_argument("--rankfile", type=str, default=None, help="Optional Open MPI rankfile (2-match run).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.mode == "topology":
        return _run_topology()
    if args.mode == "validator":
        return _run_validator_benchmarks(args.boards)
    return _run_match_benchmarks(args)


if __name__ == "__main__":
    sys.exit(main())
