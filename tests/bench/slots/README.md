> Role: reference. The kept slot demo: our own resident, the real
> `src/quants` tails, and the alternating Q4_0/Q6_K slots. History:
> `git log -- tests/bench/slots`.

# Slots

This builds the 8 KiB fixed + 2 x 4 KiB slot shape with the real
`src/quants` dequant-mmul tails, not `src/program`.

- `resident.cc` is the fixed-address dispatcher at `0x20000`. The format is
  selected by the image in the slot, not by the entry point.
- `slot_entry.cc` is the format-only tail, linked at `0x22000` or `0x23000`.
- `slots.py` builds the resident and the four slot images.

## Size check

The build enforces the 8 KiB resident and 4 KiB slot limits and prints the
current sizes. They are recorded in
[`../MEASUREMENTS.md`](../MEASUREMENTS.md). The shared output zeroing, rounding
mode and events live in the resident; the format body is the only slot content.

## Dataflow

`array_alt.py` runs all 32 tiles:

- weights: one 4096 B packed object per tile per stage. The active format sits
  at offset 0; the rest is zero. The MemTile splits the column stream into four
  per-tile objects.
- inputs: one shim MM2S stream per column, circuit-broadcast to the group's
  four compute tiles.
- outputs: four per-tile objects joined at the MemTile, one S2MM stream per
  column.
- slots: one image per slot, written as control packets on the column's
  packet-switched input channel (sharing MM2S 1; weights stay on MM2S 0).
- go: one token per tile per stage.

The sequence is:

```text
A:Q4_0  B:Q6_K  A:Q6_K  B:Q4_0
```

Both images for the next pair are loaded before the pair runs. The four slot
images are linked at the base they run from; a Q6_K image linked at `0x23000`
does not work at `0x22000`.

## Result

The default run passes on 32 tiles with the four-stage sequence. The error
figures and sizes are in [`../MEASUREMENTS.md`](../MEASUREMENTS.md).

```sh
source tools/env.sh
ARRAY_COLS=1 python tests/bench/slots/array_alt.py
ARRAY_COLS=8 python tests/bench/slots/array_alt.py
ARRAY_COLS=8 REPS=4 python tests/bench/slots/array_alt.py
```

## Overlap

Writing the inactive slot while the real mmul executes is not safe here. The
kept demo loads both images for the next pair before the pair runs.

Experiments so far:

- a single tile reproduces the hang, so it is not the MemTile join or the
  multi-column control;
- initialized slots, chunked 1 KiB transfers, a depth-2 weight buffer and
  stage weight fills serialized with `TaskGroup` all still hang;
- a control write to scratch `0x21000` during the mmul completes, so the
  control DMA itself is fine; the hang needs the write to the slot region;
- the earlier combined-weight packet cost is consistent with the write being
  serialized after the mmul, not hidden under it (see `MEASUREMENTS.md`).

`OVERLAP=1` writes slot B during the first active stage; `OVERLAP=2` preloads
the first pair and writes the later slots during B/A. Both hang with the real
tails, even at one tile. The default load happens while the core is waiting on
the go-lock; that is the safe form.

The PoC disassembly explains the false positive. The unexpanded counter loop
runs from `0x40` to `0x7e` and fits one 64-byte instruction line. The first
expanded loop runs from `0x50` to `0x9c` and crosses the `0x80` line. The first
never fetches program memory while the write lands; the second does, and the
write hangs. The PoC's counter-loop readback is therefore not a concurrent
write proof.

The safe rule is: **do not write a slot while the tile is executing.** Write
it while the tile is blocked on a lock. No core disable or reset is needed.
The worker's config/go lock is the quiescent point; wait for it, write the
inactive slot, then release the lock.

## Limits and next

- The resident is a dispatcher, not the production worker.
- Q6_K leaves little headroom in a 4 KiB slot.
- The per-stage weight object is padded to 4096 B; Q4_0 uses only part of it.
- Next: write the inactive slot while the worker is blocked on a lock, then
  move the split into `src/program`. Do not attempt a write during execution.
- No thermal soaks here; the demo is a quick correctness check.
