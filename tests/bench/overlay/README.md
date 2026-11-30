> Role: reference. The 8 KiB fixed + 2 x 4 KiB slot layout, the broadcast and
> blockwrite transactions, and the measured transport cost. The concurrent
> real-tail write is unsafe; the safe point is a lock wait. History:
> `git log -- tests/bench/overlay`.

# Program-memory overlay bench

Does one packetized stream replace 32 per-tile blockwrites for a 4 KiB
program-memory slot, and what does the transport cost?

**Correction (2026-11-30):** the concurrent write measured here uses a synthetic
slot whose loop is I-cache-resident. The real Q4_0/Q6_K tail crosses
instruction lines; writing its inactive slot while it executes hangs the tile.
The numbers in [`../MEASUREMENTS.md`](../MEASUREMENTS.md) are transport costs,
not a safe concurrent reload. The safe point is while the worker is blocked on
a lock; no core disable or reset is needed.

The answer in this layout is that the broadcast is about an order of magnitude
cheaper than blockwrite, and its write work is affordable at a lock boundary.
The production swap is placed there. These are not concurrent real-tail
numbers.

## Memory map

All 32 compute tiles use the same layout:

| range              | use                                                   |
| :----------------- | :---------------------------------------------------- |
| `0x20000..0x21fff` | resident worker, dispatcher and stack budget (8 KiB)  |
| `0x22000..0x22fff` | slot A (4 KiB)                                        |
| `0x23000..0x23fff` | slot B (4 KiB)                                        |
| `0x1f020`          | go-lock                                               |

The resident object is linked into every core's program memory. The driver
checks that its loadable program segment is at most 8192 bytes. The slot
images are built as separate Peano objects with a linker script at 0x22000 and
0x23000, padded to exactly 4096 bytes, and streamed by the host after the
xclbin is loaded. The slot source is a synthetic hot loop that fills 3984 of
the 4096 bytes with an executed dependent chain; `--slot-ops` controls the
fill.

This is an assertion on the fixed-region budget, not a linker-script region.
A production split would need the region enforced by the linker.

## Phases and overlap

All 32 cores run the same loop. Tile `(0,2)` is instrumented: its DM result is
drained to the host, the other 31 write the same result to local DM with no
output DMA.

```text
phase B:  release A
          write slot B while the synthetic slot A executes
          drain the result of A
phase A:  release B
          write slot A while the synthetic slot B executes
          drain the result of B
```

The release is a 3-word control packet (one data word) in the broadcast stream
and a `write32` per tile in the blockwrite/control transaction. The next
phase's release is issued only after the previous phase's drain, so a core
never switches into a slot that is still being written. The drain also gives
the host a phase completion time: it waits for the instrumented core to
publish.

The instrumented core's result carries the slot tag (`0xA5A5` or `0xB6B6`) and
a work accumulator. The tag must match; the maskpoll verification then checks
the start, middle and end of both slots in all 32 tiles.

## Transports

**Broadcast** is one control-packet stream in one BD:

```text
release packet                        3 words
K x 4 KiB into the inactive slot      256 six-word packets per copy
```

The stream is copied by the switchboxes to 32 `TileControl` ports, so the host
fills 4 KiB per copy (24,576 bytes on the wire for `K = 4`) and 512 KiB of PM
is written across the tiles. The packet header needs odd parity; the bench uses
the same encoder as the earlier PoC.

**Blockwrite** is command-processor work in the host transaction:

```text
32 x write32(release)
K x 32 x blockwrite(4 KiB into the inactive slot)
```

The 4 KiB payload is inline in the instruction buffer: 526,336 bytes for
`K = 4`. The CP executes the writes while the synthetic cores run. This is a
transport measurement, not a safe real-tail reload.

**Control** issues only the 32 releases. It is the phase-time floor.

## What is measured

The host times the dispatch around each phase. The dispatch includes the write
and the drain, and the drain waits for the core's output, so the phase time is
the time from release to the result. For this synthetic slot, a write that fits
under the compute phase is invisible; a write that is longer extends the phase;
a write that stalls the core also extends the phase.

The installed Peano runtime has no definition of `get_cycles()` (the compat
header declares it but the link fails), so this first version does not read a
core cycle counter. At a long synthetic phase the transport runs stay within
the phase-time noise, which bounds any stall below it; the numbers are in
[`../MEASUREMENTS.md`](../MEASUREMENTS.md). A per-core cycle counter needs the
trace unit or a supported timer path.

## Running

```sh
source tools/env.sh
python tests/bench/overlay/overlay.py                  # long phase, all modes
python tests/bench/overlay/overlay.py --iters 0       # raw write cost
python tests/bench/overlay/overlay.py --design broadcast --no-run
```

Flags:

| flag           | meaning                                                     |
| :------------- | :---------------------------------------------------------- |
| `--iters N`    | slot loop iterations; 0 gives the raw transport cost        |
| `--slot-ops N` | synthetic body size; 240 currently fills 3984 bytes         |
| `--writes K`   | copies of the 4 KiB image written per phase (default 4)     |
| `--reps N`     | timed A/B phase pairs (default 8)                           |
| `--design`     | `all`, `broadcast`, `blockwrite`, or `control`              |
| `--no-run`     | build only                                                  |

Artifacts are in `tests/bench/overlay/build/<mode>/`: the xclbin, the phase
transactions, the packet blobs, the init transaction and the poll transaction.
The host harness is built once as `build/overlay`.

## Results

Transport costs, the phase table, and the comparison with production mmul times
are in [`../MEASUREMENTS.md`](../MEASUREMENTS.md) § Program-memory slots. One
packetized broadcast replaces 32 blockwrites; the blockwrite path is
write-bound at every phase measured, while the broadcast is hidden at a long
synthetic phase and pays only its stream startup.

## Why this matters: one mmul per slot

The target is to run an mmul from slot A, let the worker block on its config
or go-lock, write the next format's tail into slot B, then release the lock and
switch. The compact broadcast is what makes an arbitrary number of
quantizations practical instead of a 16 KiB packing problem; the same mechanism
swaps a prologue or epilogue function. Blockwrite only works at a coarse
boundary or amortized over several calls. The transport numbers and the
transport-vs-mmul comparison are in
[`../MEASUREMENTS.md`](../MEASUREMENTS.md).

## Caveats

- Only tile `(0,2)` reports a result. All 32 tiles execute the same slots and
  all 32 are written; a per-column report would need MemTile joins.
- The 8 KiB fixed region is checked by size, not by the linker.
- The slot is synthetic. Its loop is I-cache-resident. The real Q4_0/Q6_K tail
  crosses instruction lines, and a concurrent write hangs it; the lock-wait
  form is the safe one.
- The phase time cannot separate a small stall from a write that is still on
  the critical path. Use a long phase to bound a stall and `--iters 0` for the
  raw transport cost.
- The blockwrite instruction buffer is about 0.5 MiB at `K = 4`; `K` is the
  scaling knob.
- Clocks are not locked. Compare values from one boot.

## Prior findings

The earlier PoC (`tests/poc/overlay.md`) established the pieces this bench
depends on: one BD can carry hundreds of inline control packets; a control
header with even parity is silently dropped; a shim channel has 16 BDs; and
blockwrite is CP-throughput-bound. The old cost baseline and the `slot`/`switch`
modes are in `git log -- tests/poc`.
