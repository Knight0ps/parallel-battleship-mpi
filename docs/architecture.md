# System Design and Protocol Architecture

## 1. Distributed Process Topology

The system executes multiple independent Battleship matches concurrently over MPI using a strict hub-and-spoke topology. Every process runs in an isolated address space. Players hold only their private fleet buffer and a local tracking buffer of shots fired against their opponent; no player process ever communicates directly with another player process, even when co-located on the same physical host.

In the default 5-process deployment (2 concurrent matches):

| MPI Rank | Process Role | Match | Default Two-Host Placement | Three-Host Variant |
|---|---|---|---|---|
| `0` | Central Referee | All matches | Host 1 (`slot 0`) | Host 0 (dedicated coordinator) |
| `1` | Player A | Match 1 | Host 1 (`slot 1`) | Host 1 (`slot 0`) |
| `2` | Player B | Match 1 | Host 2 (`slot 0`) | Host 2 (`slot 0`) |
| `3` | Player C | Match 2 | Host 1 (`slot 2`) | Host 1 (`slot 1`) |
| `4` | Player D | Match 2 | Host 2 (`slot 1`) | Host 2 (`slot 1`) |

Placing Players A and C on Host 1 and Players B and D on Host 2 ensures that every match spans the network boundary rather than allowing one match to run entirely over shared memory while the other crosses TCP. Co-locating Rank 0 on Host 1 eliminates the need for a third machine while keeping cross-host round-trips symmetric per match (one local IPC hop and one network hop per two-turn exchange).

```mermaid
flowchart LR
    subgraph H1["Host 1 (node1)"]
        P1["Rank 1: Player A (Match 1)"]
        R0["Rank 0: Central Referee"]
        P3["Rank 3: Player C (Match 2)"]
    end

    subgraph H2["Host 2 (node2)"]
        P2["Rank 2: Player B (Match 1)"]
        P4["Rank 4: Player D (Match 2)"]
    end

    P1 <-->|"Shared-Memory BTL"| R0
    P3 <-->|"Shared-Memory BTL"| R0
    R0 <-->|"TCP / Network BTL"| P2
    R0 <-->|"TCP / Network BTL"| P4
```

For general scaling tests (`--matches K`), Rank 0 multiplexes `K` independent matches across `2K + 1` processes, mapping player `rank >= 1` to match index `(rank - 1) // 2` in `O(1)`.

---

## 2. Flat 1D Memory Representation and Edge Arithmetic

All board state is stored in contiguous 225-element C-integer buffers (`array.array('i', [0] * 225)`), matching `MPI.INT` directly without Python object pickling or 2D nested lists.

* **Forward mapping**: `index = row * 15 + col` for `0 <= row, col < 15`
* **Inverse mapping**: `row = index // 15`, `col = index % 15`

Cell encodings:
* **Player and Referee Fleet Buffer (`board[225]`)**: `0` = empty water, `1..12` = ship identifier, `-1` = cell hit.
* **Referee Shot Bitmap (`targeted[225]`)**: `0` = untargeted, `1` = already fired upon (tracks prior misses as well as hits without altering the `0` encoding of empty cells in `board[225]`).
* **Player Opponent Tracking Buffer (`enemy_board[225]`)**: `0` = unknown, `-1` = confirmed hit, `-2` = confirmed miss.

### Preventing 1D Row-Wrap Bugs

In a flat array of width 15, cell `14` (`row 0, col 14`) is adjacent in memory to cell `15` (`row 1, col 0`). Naive horizontal neighbor offsets (`index - 1`, `index + 1`) wrap across opposite edges of the board. Both `orthogonal_neighbors()` in `strategy.py` and `validate_board()` in `board.py` check decoded column coordinates before horizontal stepping:

```text
Row 0: [  0 |  1 | ... | 13 | 14 ]  <-- col == 14: right step (+1) prohibited
Row 1: [ 15 | 16 | ... | 28 | 29 ]  <-- col == 0 : left step  (-1) prohibited
```

### Single-Pass 1D Board Validation

Each fleet consists of 12 ships occupying 41 cells:

| Ship Class | Length | Count | Total Cells |
|---|---|---|---|
| Carrier | 6 | 1 | 6 |
| Cruiser | 5 | 2 | 10 |
| Battleship | 4 | 2 | 8 |
| Submarine | 3 | 3 | 9 |
| Patrol boat | 2 | 4 | 8 |

When a player submits `board[225]`, the referee validates four invariants in one linear scan using 1D per-ship bounding accumulators (`counts[12]`, `min_rows[12]`, `max_rows[12]`, `min_cols[12]`, `max_cols[12]`):
1. Every cell lies in `0..12`.
2. Total non-zero cells equal `41`.
3. For each ship ID `s` in `1..12`, `counts[s - 1] > 0`, and either `(row_span == 1 and col_span == count)` or `(col_span == 1 and row_span == count)`. By the pigeonhole principle, `count` distinct cells confined within a 1-by-`count` bounding box must occupy every cell contiguously with no gaps, diagonals, L-bends, overlaps, or row wraps.
4. The histogram of `counts[0..11]` equals `{6: 1, 5: 2, 4: 2, 3: 3, 2: 4}`. Because every ship class has a unique length, `SHIP_NAME_BY_LENGTH[counts[s - 1]]` identifies the exact ship class when `remaining[s - 1]` reaches zero, independent of how ship IDs `1..12` were ordered.

---

## 3. Wire Protocol and Asynchronous Match Multiplexing

All point-to-point transfers use typed `MPI.INT` buffers (`Send`, `Recv`, `Isend`, `Irecv`).

| Tag | ID | Direction | Buffer Shape (`MPI.INT`) | Payload Definition |
|---|---|---|---|---|
| `TAG_BOARD` | `10` | Player -> Ref | `int[225]` | Candidate 1D fleet layout (`0..12`). |
| `TAG_BOARD_ACK` | `11` | Ref -> Player | `int[1]` | `0` = accepted, `1` = invalid (up to 3 attempts). |
| `TAG_START` | `12` | Ref -> Player | `int[1]` | `1` = initial shooter, `0` = initial defender. |
| `TAG_SHOT` | `13` | Player -> Ref | `int[1]` | Target flat cell index (`0..224`). |
| `TAG_RESULT` | `14` | Ref -> Match Pair | `int[4]` | `[shooter_rank, index, result_code, defender_ships_afloat]`. |
| `TAG_END` | `15` | Ref -> Match Pair | `int[1]` | `winner_rank` (`0` if both disqualified during placement). |
| `TAG_END_ACK` | `16` | Player -> Ref | `int[1]` | `[player_rank]` confirming loop exit and FIFO drain. |
| `TAG_PRINT_REQ` | `17` | Ref -> Player | `int[1]` | `[turn_number]` granting exclusive `stdout` print token. |
| `TAG_PRINT_DONE` | `18` | Player -> Ref | `int[1]` | `[player_rank]` releasing `stdout` print token. |
| `TAG_OBJECTION` | `19` | Player -> Ref | `int[4]` | `[defender_rank, index, referee_code, expected_code]`. |

Result codes in `TAG_RESULT`:
* `0` (`RES_MISS`): Valid shot on empty water; turn passes to opponent.
* `1` (`RES_HIT`): Valid shot hitting an afloat ship cell; turn passes to opponent.
* `2` (`RES_SUNK`): Valid shot sinking a ship with other ships still afloat; turn passes to opponent.
* `3` (`RES_GAME_OVER`): Valid shot sinking the final remaining ship cell; shooter wins.
* `4` (`RES_REPEAT_CELL`): Invalid shot targeting a previously fired cell; shooter retains turn (+1 strike).
* `5` (`RES_OUT_OF_TURN`): Invalid shot sent while opponent holds turn; turn unchanged (+1 strike).
* `6` (`RES_OUT_OF_RANGE`): Invalid shot outside `0..224`; shooter retains turn (+1 strike).

### End-to-End Message Sequence

```mermaid
sequenceDiagram
    participant A as "Rank 1: Player A"
    participant R as "Rank 0: Referee"
    participant B as "Rank 2: Player B"
    participant C as "Rank 3: Player C"
    participant D as "Rank 4: Player D"

    Note over A,D: Concurrent fleet generation (distinct PRNG seeds per rank)
    C->>R: TAG_BOARD (int[225])
    R-->>C: TAG_BOARD_ACK (0)
    A->>R: TAG_BOARD (int[225])
    R-->>A: TAG_BOARD_ACK (0)
    B->>R: TAG_BOARD (int[225])
    R-->>B: TAG_BOARD_ACK (0)

    Note over A,B: Match 1 transitions to PLAY without waiting for Rank 4
    R->>A: TAG_START (1)
    R->>B: TAG_START (0)

    A->>R: Isend(TAG_SHOT, idx)
    Note over A: Precompute speculative next target before Wait()
    D->>R: TAG_BOARD (int[225])
    R-->>D: TAG_BOARD_ACK (0)
    R->>C: TAG_START (1)
    R->>D: TAG_START (0)

    R->>A: TAG_RESULT [1, idx, code, afloat]
    R->>B: TAG_RESULT [1, idx, code, afloat]
    Note over B: Cross-check against local board; fire next turn

    Note over A,B: Match 1 concludes (Code 3 or 3 strikes) while Match 2 continues
    R->>A: TAG_END (winner)
    R->>B: TAG_END (winner)
    A->>R: TAG_END_ACK
    B->>R: TAG_END_ACK

    Note over A,D: After all matches drain TAG_END_ACK, run MPI_Reduce and MPI_Gather
```

### Independent Per-Match State Machine

Rank 0 stores an independent `MatchState` instance per match and processes all incoming traffic through a single non-starving `comm.Recv(..., source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG)` event loop. A slow or penalized player in Match 1 never delays packet dispatch for Match 2.

```mermaid
stateDiagram-v2
    [*] --> PLACEMENT
    PLACEMENT --> PLACEMENT: "Valid board (1st player) or strike < 3"
    PLACEMENT --> PLAY: "Both boards accepted (send TAG_START)"
    PLACEMENT --> ENDED: "3 invalid boards after peer placement completes (send TAG_END)"
    PLAY --> PLAY: "Valid shot (codes 0,1,2) -> flip turn"
    PLAY --> PLAY: "Invalid shot (codes 4,5,6) and strikes < 3 -> keep turn"
    PLAY --> ENDED: "Code 3 (all 41 cells hit) or 3rd invalid shot (send TAG_END)"
    ENDED --> [*]: "Both players return TAG_END_ACK"
```

---

## 4. Non-Blocking Communication Overlap and Deadlock Freedom

### Overlapping Network Latency with Move Calculation

During the `PLAY` phase, player processes avoid idle blocking across network hops by overlapping MPI transfer latency with 1D placement-density scoring:

1. **Post `Irecv` first**: `recv_req = comm.Irecv([ctrl_buf, MPI.INT], source=0, tag=MPI.ANY_TAG)` is posted before transmitting any shot so an incoming packet always finds a pre-posted receive buffer.
2. **Transmit via `Isend`**: On an active turn, `send_req = comm.Isend([shot_buf, MPI.INT], dest=0, tag=TAG_SHOT)` hands the 4-byte index to the MPI progress engine and returns immediately.
3. **Compute during flight**: Before calling `Wait()`, the shooter runs `HuntTargetSelector.select_shot(enemy_board, pending_idx=shot)`, sliding remaining ship lengths across all horizontal and vertical 1D spans (`~1,500` span checks) to precompute `speculative_next`. On a miss (`RES_MISS`), `speculative_next` is promoted directly to the next turn's shot in `O(1)`. On a hit (`RES_HIT` / `RES_SUNK`), the player uses the *defender* `Irecv` wait window while the opponent shoots to recompute target-cluster neighbors.
4. **Synchronize**: `send_req.Wait()` and `recv_req.Wait(status)` complete the round-trip.

### Four Invariants Preventing Deadlock

Circular wait cannot occur under any combination of host latencies, placement delays, or 3-strike forfeitures:

1. **Wildcard Central Receiver**: Rank 0 never posts a rank-specific `Recv` during `PLACEMENT` or `PLAY` (except the bounded `TAG_PRINT_DONE` reply immediately after granting a print token to an active player waiting in `Irecv(ANY_TAG)`).
2. **Pre-Posted Wildcard Tag Reception on Players**: After placement, players receive all control and data frames with `tag=MPI.ANY_TAG`, handling `TAG_START`, `TAG_RESULT`, `TAG_PRINT_REQ`, and `TAG_END` in any arrival order. If Player A is disqualified on 3 invalid boards while Player B is waiting to start, Rank 0 completes B's placement handshake and sends `TAG_END` directly; B catches `TAG_END` cleanly instead of blocking on `TAG_START`.
3. **Bounded Small Payloads**: Every control/shot message is `1` to `4` integers (`4` to `16` bytes), and board transfers are `225` integers (`900` bytes), well below eager-protocol thresholds while still backed by guaranteed matching receives.
4. **FIFO Quiescence Drain (`TAG_END_ACK`)**: Under adversarial out-of-turn fault injection, a match can forfeit while the honest player already has an `Isend(TAG_SHOT)` in flight. When players receive `TAG_END`, they reply with `TAG_END_ACK`. By MPI's non-overtaking FIFO message ordering rule between any `(sender, receiver, communicator)` pair, any `TAG_SHOT` sent prior to `TAG_END_ACK` must arrive at Rank 0 before `TAG_END_ACK`. Rank 0 remains in its `ANY_SOURCE` loop (ignoring late shots on `ENDED` matches) until all `2K` `TAG_END_ACK` packets arrive, ensuring zero unmatched point-to-point packets exist when `MPI_Reduce`, `MPI_Gather`, and `MPI_Finalize` execute.

### Serialized Screen Output

When multiple processes across remote SSH daemons write multi-line ASCII boards concurrently, Open MPI's `iof` (I/O forwarding) stream interleaves lines arbitrarily. To keep terminal logs deterministic without sharing player boards:
* Rank 0 prints one single-line event per shot.
* Every `N` turns (`--print-interval N`), Rank 0 pauses its own logging, sends `TAG_PRINT_REQ` to the first player of that match, and waits for `TAG_PRINT_DONE` after the player formats its entire 15x15 board into one string and flushes `stdout`, then repeats for the second player. At most one rank across the cluster writes to `stdout` at any time.

---

## 5. Timing Measurements and Scaling Analysis

Benchmarks were collected with `MPI.Wtime()` (`benchmark.py --mode matches`, `hunt` strategy, `--print-interval 0`) under two configurations:
1. **Single-Host Shared Memory**: Apple Silicon macOS host running Open MPI 5.0.11 (`sm` / `vader` shared-memory transport).
2. **Two-Host Networked Cluster**: Two isolated Linux nodes (`node1` running Ranks `0, 1, 3`; `node2` running Ranks `2, 4`) communicating over TCP sockets (`btl_tcp`) via SSH.

### Ping-Pong Baseline (`ping_pong.py`)

* **Single-host shared memory**: `17.62 us` average round-trip time (RTT).
* **Two-host TCP bridge (`node1 <-> node2`)**: `6,310.23 us` (`6.31 ms`) average RTT including TCP stack traversal and containerized virtual NIC switching.

### Multi-Match `MPI.Wtime()` Scaling

| Concurrent Matches | MPI Ranks | Total Shots (~Mean) | Single-Host Mean (s) | Two-Host TCP Mean (s) |
|---|---|---|---|---|
| `1` (`A-B`) | `3` | ~245 | `0.1517` | `0.1150` |
| `2` (`A-B`, `C-D`) | `5` | ~490 | `0.1612` | `0.1321` |
| `4` (`A-B` .. `G-H`) | `9` | ~1,010 | `0.2070` | `0.1803` |

### Key Observations

1. **Sub-Linear Wall-Time Growth Across Concurrent Matches**: Going from 1 match (`3` ranks) to 2 simultaneous matches (`5` ranks) doubles the total messages and ship-density computations, yet elapsed wall time grows by only **`6.2%` (`+9.5 ms`)** on a single host and **`14.9%` (`+17.1 ms`)** across two networked hosts. At 4 concurrent matches (`9` ranks, 4x total work), wall time increases by only `36.4%` (`2.93x` effective throughput speedup over running 4 matches sequentially).
2. **Effect of Network Transport and Computation Overlap**: Across two hosts, half of the players (`Ranks 2` and `4` on `node2`) traverse TCP sockets for every `TAG_SHOT` and `TAG_RESULT`, whereas `Ranks 1` and `3` on `node1` talk to `Rank 0` locally. Because each player computes its ~1,500-span 1D placement-density heatmap *inside* the `Isend`/`Irecv` wait window (and during opponent turns), network round-trip latency is hidden behind useful CPU work rather than adding serially to CPU think time.
3. **Multi-Threaded Validation vs. Process-Level Parallelism**: Benchmarking `validate_boards_batch` over 2,000 boards in CPython (`benchmark.py --mode validator`) yields `28,605 boards/s` on 1 thread vs. `23,320 boards/s` on 2 threads and `23,100 boards/s` on 4 threads. Because pure-Python integer loops contend on the CPython Global Interpreter Lock (GIL), thread-pool synchronization adds slight overhead rather than parallel speedup, highlighting why MPI's multi-process distributed-memory model is essential in Python for true parallel CPU execution across cores and hosts.
