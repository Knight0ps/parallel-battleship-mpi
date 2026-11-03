"""Two-process MPI round-trip latency and connectivity check."""

import argparse
from array import array
import sys
from mpi4py import MPI

TAG_PING = 1
TAG_PONG = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Two-rank MPI integer ping-pong check.")
    parser.add_argument("--rounds", type=int, default=100, help="Number of round-trips to measure.")
    return parser.parse_args()


def main() -> int:
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    host = MPI.Get_processor_name()

    if size != 2:
        if rank == 0:
            sys.stderr.write(f"ping_pong requires exactly 2 MPI processes (got {size}).\n")
        return 1

    args = parse_args()
    rounds = max(1, args.rounds)
    buf = array("i", [0])

    comm.Barrier()
    start = MPI.Wtime()

    if rank == 0:
        peer_host = comm.recv(source=1, tag=0)
        for step in range(rounds):
            buf[0] = step + 1
            comm.Send([buf, MPI.INT], dest=1, tag=TAG_PING)
            comm.Recv([buf, MPI.INT], source=1, tag=TAG_PONG)
            if buf[0] != step + 2:
                sys.stderr.write(f"Unexpected reply payload {buf[0]} at round {step}.\n")
                return 1
        elapsed = MPI.Wtime() - start
        avg_us = (elapsed / rounds) * 1e6
        print(
            f"Ping-pong OK: rank 0 ({host}) <-> rank 1 ({peer_host}) | "
            f"{rounds} rounds in {elapsed * 1e3:.3f} ms ({avg_us:.2f} us/RTT)"
        )
    else:
        comm.send(host, dest=0, tag=0)
        for _ in range(rounds):
            comm.Recv([buf, MPI.INT], source=0, tag=TAG_PING)
            buf[0] += 1
            comm.Send([buf, MPI.INT], dest=0, tag=TAG_PONG)

    return 0


if __name__ == "__main__":
    sys.exit(main())
