# parallel-battleship-mpi

Distributed multi-match Battleship implemented in Python with `mpi4py`. A central referee process (`Rank 0`) multiplexes two (or `K`) independent matches concurrently across networked hosts using flat 1D board buffers (`array('i', [0] * 225)`), `MPI.ANY_SOURCE` scheduling, and non-blocking `Isend`/`Irecv` shot pipelines that overlap network latency with move selection.

For full protocol specifications, sequence diagrams, match state machines, deadlock-freedom invariants, and `MPI.Wtime()` scaling analysis, see [docs/architecture.md](docs/architecture.md).

## Features

* **Asynchronous Multi-Match Multiplexing**: Rank 0 drives `1`, `2`, `4`, or `K` independent matches concurrently (`--matches K` across `2K + 1` MPI processes) through a single `MPI.ANY_SOURCE` event loop with zero cross-match blocking.
* **Strict 1D Contiguous Buffers**: All `15 x 15` board structures use flat 225-element C-integer arrays (`array('i')`) indexed via `row * 15 + col` and transmitted through typed `MPI.INT` buffer calls.
* **Communication-Computation Overlap**: Players transmit shots via `MPI_Isend`, post `MPI_Irecv` for referee replies, and use the network round-trip window before `Wait()` to score and precompute their next move.
* **Edge-Safe Hunt-and-Target Strategy**: Combines 1D ship-density scoring in hunt mode with orthogonal neighbor and collinear-endpoint prioritization after hits, clearing active clusters on ship sink and guarding against 1D row wrapping at columns `0` and `14`.
* **Defender Outcome Cross-Checking**: Defending players independently verify every incoming `TAG_RESULT` packet against their local 1D fleet state and emit a `TAG_OBJECTION` frame if a discrepancy is detected.
* **Protocol Fault Injection**: Built-in adversarial player modes (`--fault-player`, `--fault-profile`) inject malformed boards, out-of-turn shots, out-of-bounds indices, and duplicate-cell shots to verify 3-strike disqualification and forfeiture under concurrent load.
* **Multi-Threaded Board Validation**: Supports configurable worker thread counts (`--validator-threads`) and batch validation benchmarking across `1`, `2`, and `4` threads.
* **Collective Telemetry Aggregation**: Collects global shot totals, hit rates, and protocol strike counts via `MPI_Reduce` and per-rank accuracy summaries via `MPI_Gather` after draining all point-to-point traffic.

---

## Architecture Overview

In the default 5-rank configuration, two matches execute concurrently across two machines without any direct player-to-player messaging:

* **Rank 0 (`Referee`)**: Validates 1D fleet layouts, tracks remaining cells for all 12 ships per player, enforces turn/range/repeat-cell rules (3 strikes trigger disqualification or match forfeiture), serializes periodic board snapshots, and aggregates final telemetry via `MPI_Reduce` and `MPI_Gather`.
* **Match 1**: `Rank 1` (Player A, Host 1) vs. `Rank 2` (Player B, Host 2).
* **Match 2**: `Rank 3` (Player C, Host 1) vs. `Rank 4` (Player D, Host 2).

```mermaid
flowchart TD
    R["Rank 0: Central Referee (MPI.ANY_SOURCE Event Loop)"]
    subgraph M1["Match 1"]
        A["Rank 1: Player A (Host 1)"]
        B["Rank 2: Player B (Host 2)"]
    end
    subgraph M2["Match 2"]
        C["Rank 3: Player C (Host 1)"]
        D["Rank 4: Player D (Host 2)"]
    end

    A <-->|"TAG_BOARD / Isend(TAG_SHOT) / TAG_RESULT"| R
    B <-->|"TAG_BOARD / Isend(TAG_SHOT) / TAG_RESULT"| R
    C <-->|"TAG_BOARD / Isend(TAG_SHOT) / TAG_RESULT"| R
    D <-->|"TAG_BOARD / Isend(TAG_SHOT) / TAG_RESULT"| R
```

---

## Repository Layout

| Path | Purpose |
|---|---|
| `battleship.py` | CLI entry point, process-count verification, and rank dispatch. |
| `protocol.py` | Wire tags, result codes (`0..6`), fleet constants, and 1D coordinate conversions (`index = row * 15 + col`). |
| `board.py` | 1D `array('i')` board allocation, random ship generator, text file parser, single-thread and multi-thread board validators, and ASCII formatter. |
| `strategy.py` | Uniform random selector and edge-safe 1D Hunt-and-Target selector with ship-density scoring. |
| `referee.py` | Asynchronous `MPI.ANY_SOURCE` multi-match coordinator, cheat detection, print-token serializer, and collective stats aggregator. |
| `player.py` | Player lifecycle, non-blocking `Isend`/`Irecv` overlap loop, defender outcome cross-checking, and protocol fault injection. |
| `ping_pong.py` | Two-rank integer round-trip latency and connectivity test. |
| `benchmark.py` | `MPI.Wtime()` scaling harness (`1, 2, 4` matches), rank-to-host topology verifier, and threaded validator benchmark. |
| `test_battleship.py` | Unit tests covering 1D indexing, board validation edge cases, row-wrap guards, referee rules, and defender cross-checks. |
| `hostfile.example` | Sample Open MPI host inventory for two physical machines. |
| `rankfile.example` | Sample Open MPI rank-to-host pinning rules. |
| `docker-compose.yml` | Self-contained two-node Linux SSH/Open MPI cluster (`node1`, `node2`) for networked execution on a single machine. |
| `docs/architecture.md` | Detailed system design, wire protocol, deadlock proof, and benchmark measurements. |

---

## Setup

Requires Python 3.9+ and an MPI implementation such as Open MPI (`mpicc`, `mpirun`).

```bash
# macOS (Homebrew)
brew install open-mpi

# Debian / Ubuntu
sudo apt-get update && sudo apt-get install -y openmpi-bin libopenmpi-dev

# Create virtual environment and install mpi4py
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Run the unit test suite:

```bash
.venv/bin/python -m unittest discover -p "test_*.py" -v
```

---

## Running on a Single Machine

Verify local MPI point-to-point transport first:

```bash
mpirun -np 2 .venv/bin/python ping_pong.py --rounds 100
```

Run the default 2-match game (strictly requires `-np 5` unless `--matches` is specified):

```bash
mpirun --oversubscribe -np 5 .venv/bin/python battleship.py
```

Common options:

```bash
# Reproducible run with player board snapshots every 10 turns
mpirun --oversubscribe -np 5 .venv/bin/python battleship.py --seed 42 --print-interval 10

# Compare 1 match (3 ranks), 2 matches (5 ranks), and 4 concurrent matches (9 ranks)
mpirun --oversubscribe -np 3 .venv/bin/python battleship.py --matches 1 --print-interval 0
mpirun --oversubscribe -np 5 .venv/bin/python battleship.py --matches 2 --print-interval 0
mpirun --oversubscribe -np 9 .venv/bin/python battleship.py --matches 4 --print-interval 0

# Inject malformed boards and out-of-turn / out-of-range / duplicate shots on Rank 2
mpirun --oversubscribe -np 5 .venv/bin/python battleship.py --fault-player 2 --print-interval 0

# Trigger 3-strike board disqualification on Rank 2 during placement
mpirun --oversubscribe -np 5 .venv/bin/python battleship.py --fault-player 2 --fault-profile bad-boards

# Benchmark 1/2/4-match MPI_Wtime scaling and 1/2/4-thread board validation
.venv/bin/python benchmark.py --mode matches --trials 5
.venv/bin/python benchmark.py --mode validator --boards 2000
```

Load custom boards from disk by placing `player_1.txt` .. `player_4.txt` (each containing 225 whitespace-separated integers in `0..12`, `#` comments allowed) inside a folder and passing `--board-dir <folder>`.

---

## Running Across Two Networked Machines

1. Ensure both machines have identical paths to the repository and `.venv`, and passwordless SSH access between hosts.
2. Copy `hostfile.example` to `hostfile` and `rankfile.example` to `rankfile`, replacing `host1` and `host2` with your machine hostnames or LAN IP addresses:

   ```text
   # rankfile
   rank 0=host1 slot=0
   rank 1=host1 slot=1
   rank 2=host2 slot=0
   rank 3=host1 slot=2
   rank 4=host2 slot=1
   ```
   *(To run Rank 0 on a dedicated third computer, map `rank 0=host0 slot=0` and include `host0 slots=1` in `hostfile`.)*

3. Verify cross-host connectivity and rank placement, then run the matches:

   ```bash
   # Step 1: Verify cross-host RTT
   mpirun --host host1:1,host2:1 -np 2 .venv/bin/python ping_pong.py

   # Step 2: Confirm rank-to-host mapping (Open MPI 5.x syntax)
   mpirun --hostfile hostfile --map-by rankfile:file=rankfile -np 5 .venv/bin/python benchmark.py --mode topology

   # Step 3: Run the two concurrent matches across both hosts
   mpirun --hostfile hostfile --map-by rankfile:file=rankfile -np 5 .venv/bin/python battleship.py
   ```
   *(On Open MPI 4.x, replace `--map-by rankfile:file=rankfile` with `--rankfile rankfile`.)*

---

## Two-Host Network Simulation with Docker Compose

To execute across two isolated Linux network nodes (`node1` and `node2`) over SSH and TCP on a single workstation:

```bash
docker compose up -d --build

# Verify Rank 0,1,3 on node1 and Rank 2,4 on node2
docker exec -u mpiuser mpi-battleship-node1 \
  mpirun --oversubscribe --hostfile /workspace/docker/hostfile.cluster \
  --map-by rankfile:file=/workspace/docker/rankfile.cluster \
  -np 5 python3 /workspace/benchmark.py --mode topology

# Run two-match game over TCP between node1 and node2
docker exec -u mpiuser mpi-battleship-node1 \
  mpirun --oversubscribe --hostfile /workspace/docker/hostfile.cluster \
  --map-by rankfile:file=/workspace/docker/rankfile.cluster \
  -np 5 python3 /workspace/battleship.py --print-interval 50

# Run multi-match scaling benchmarks across node1 and node2
docker exec -u mpiuser mpi-battleship-node1 \
  python3 /workspace/benchmark.py --mode matches --trials 5 \
  --hostfile /workspace/docker/hostfile.cluster \
  --rankfile /workspace/docker/rankfile.cluster

docker compose down
```

---

## Sample Output

```text
[Referee] Match 1 (A-B) | Turn 1 | Rank 1 -> (5,9)   : MISS
[Referee] Match 2 (C-D) | Turn 1 | Rank 3 -> (8,6)   : MISS
[Referee] Match 2 (C-D) | Turn 2 | Rank 4 -> (6,8)   : MISS
[Referee] Match 1 (A-B) | Turn 2 | Rank 2 -> (9,5)   : MISS
...
[Referee] Match 2 (C-D) | Turn 9 | Rank 3 -> (3,9)   : HIT, Submarine sunk
[Referee] Match 1 (A-B) | Turn 23 | Rank 1 -> (9,8)  : HIT, Battleship sunk
...
[Referee] Match 2 (C-D) finished | Winner: Rank 4 after 238 turns
[Referee] Match 1 (A-B) finished | Winner: Rank 1 after 245 turns

[Referee] Match Summary
  Match 1 (A-B) | Winner: Rank 1 | Turns: 245 | Rank 1: 41/123 hits | Rank 2: 38/122 hits
  Match 2 (C-D) | Winner: Rank 4 | Turns: 238 | Rank 3: 39/119 hits | Rank 4: 41/119 hits
[Referee] Collective Stats | Total shots: 483 | Total hits: 159 (32.9%) | Rejected boards: 0 | Invalid shots: 0
  Rank 1 -> shots: 123, hits: 41 ( 33.3%), ships afloat:  2
  Rank 2 -> shots: 122, hits: 38 ( 31.1%), ships afloat:  0
  Rank 3 -> shots: 119, hits: 39 ( 32.8%), ships afloat:  0
  Rank 4 -> shots: 119, hits: 41 ( 34.5%), ships afloat:  1
[Referee] Elapsed wall time: 0.161174 s
```

---

## CLI Reference (`battleship.py`)

| Flag | Default | Description |
|---|---|---|
| `--matches K` | `2` | Number of simultaneous matches (`mpirun -np` must equal `2K + 1`). |
| `--strategy {hunt,random}` | `hunt` | Target selection algorithm (`hunt` uses 1D ship-density + orthogonal neighbor tracking). |
| `--print-interval N` | `20` | Turns between token-serialized player board snapshots (`0` disables board dumps). |
| `--seed SEED` | `None` | Optional deterministic base seed (mixed uniquely per player rank). |
| `--board-dir DIR` | `None` | Load initial player boards from `DIR/player_<rank>.txt` when present. |
| `--validator-threads N` | `1` | Thread count used by referee board validation. |
| `--fault-player RANK` | `None` | Configure a player rank to inject protocol violations for verification. |
| `--fault-profile {mixed,bad-boards}` | `mixed` | Violation sequence (`mixed` tests board + shot violations; `bad-boards` tests 3-board disqualification). |
| `--quiet` | `False` | Suppress referee console output during raw timing runs. |
