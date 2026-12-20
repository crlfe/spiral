> Role: reference. Current as of 2026-12-20. History: `git log -- src/next/README.md`.

# Next-Generation Swing Architecture

This design will eventually replace `src/program` and serve as the basis for an
integrated suite of tests and benchmarks. Part of this evolution is moving away
from the ObjectFifo abstraction and some terminology choices that proved to be
a problem in the previous design.

- Single fixed configuration of the NPU using low-level MLIR.
- Runtime programs overlap transfers and execution.
- Compute programs are built for the fixed configuration and loaded dynamically.

## Layout

- `npu/design.py`: fixed topology, contexts, rings, and DMA programs.
- `npu/dynamic_dma.py`: compute-pushed channels and a ping-pong receive with
  runtime-patched transfer lengths.
- `npu/grouped_loop.h`: grouped tail decomposition for C++ kernels.
- `npu/pinned.py`: pinned switchbox and shim routing for the broadcast tree.
- `build.py`: build the fixed design and emit `build/train_template.h` and
  `build/xclbin.txt`.
- `npu/command.py`: command-stream chunking and template-header emission.
- `host/plan.h`, `host/runner.h`, `host/runner.cc`: C++ train plan and runner
  implementation. A train's waves are reduction steps; config word 1 clears the
  persistent accumulator on the first step.
- `npu/q4_0_tile.aie.cc`: one real Q4_0 64-row x 16-column compute tile.
- `npu/q6_k_tile.aie.cc`: one real Q6_K 256-row x 16-column compute tile.
- [`../../integrations/llama.cpp/spiral_planner.h`](../../integrations/llama.cpp/spiral_planner.h):
  GGML-facing planner declaration.

Build the Q4_0/Q6_K templates and run the multi-wave runner test:

```sh
source tools/env.sh
python tests/next/host/run.py
```

Tests and benchmarks live in [`../../tests/next`](../../tests/next).

## Broadcast paths

Per-group and global data broadcasts share a packet stream into each group's
MemTile broadcast ring, which fans the payload out to the four compute tiles.
Control packets bypass the ring on a separate switchbox lane and go directly
to each compute tile's `TileControl` port. This keeps slot/control traffic out
of the data buffers while keeping per-group and global modes available for both
planes.

## Split objects

The host packs each row of a split stream as full objects plus one tail object,
so an object never crosses a row tile. Compute programs can therefore process
one row tile at a time without a row-boundary check. Column tiles are exact; the
host does not round them up to a quad.

## Cascade chains

East cascade edges connect group `g` to group `g+1` for each compute index. The
chain mode is runtime data rather than a compile-time choice. Chain ends write
the sum; non-writers leave the output ring untouched and the runtime sequence
drains only the writers.

## Terminology

### NPU

- The NPU is organized into eight groups (mlir-aie calls these columns)
- Each group has four compute tiles, one memory tile, and one shim tile
- Design: a fixed configuration loaded onto the NPU, which includes setting up the on-chip network and DMA controllers
- Control program: code that runs on the NPU control processor to centrally orchestrate data transfers
- Compute program: code that runs on the NPU compute tiles to process data

- Buffer: NPU tile-local allocation of memory, sized in bytes
- Lock: NPU tile-local hardware lock. Most locks are either prod (producer acquires before writing, consumer releases when emptied) or cons (consumer acquires before reading, producer releases when filled).
- Slot: a buffer with associated prod and cons locks.
- Ring: fixed-depth sequence of slots

### Scheduling

- Wave: one frontier of independent operations issued together; no two share
  a group.
- Wave train (train): a run of consecutive waves whose split (weight) values are
  all known when the train is dispatched, so the train's weights can be packed
  into one buffer, replacing per-wave split fills with one fill per group. A
  wave's broadcast (activations) may depend on an earlier wave's output. A train
  ends where a result selects a later wave's weights (MoE routing, early exit,
  speculative acceptance), because those values are not known until the
  selecting output reaches the host.
- Split-ahead: issue a later wave's split before the previous wave's output
  drain completes. The mmul harness uses it by default within a train, one wave
  ahead for a two-slot split ring; the definition of a train does not depend on
  it, and a train-level split fill subsumes it.

### Memory

These types are logical views of a portion of memory, and their meanings will
often depend on the particular control program, compute program, and runtime
parameters.

- Vector: has scalar elements, counted by elems
- Matrix: has scalar elements, counted by rows, cols, and elems (rows*cols)
- Array: has arbitrary items, counted by len
- Chunk: a rectangular region of a matrix
- Slice: a contiguous range of complete rows (or columns) in a matrix
- Block: a contiguous range of memory, sized in bytes

For example: Consider part of a simplified matrix multiplication data flow.
A memory tile DMA transfer fills a 16KB buffer. That buffer is split so that
DMA transfers send each of four associated compute tiles a separate 4KB block.
Because transfer between tiles is streamed, a compute tile can receive that
into a 1KB buffer (which will be filled four times). The compute tile's 1KB
buffer is interpreted as multiple blocks of quantized weights. Our example code
reads a block of scales and another of values from each block of quantized
weights. It unpacks the weights into another buffer that has a fixed maximum
size, but the matrix dimensions of that buffer depend on the particular
quantization format.

## Attention integrations hooks

The decode attention path adds a persistent host-cache BO and per-wave
config/command hooks to the fixed template:

- runtime buffers: `buf`, `split`, `config`, `cache`, then scalar `position`;
  `cache` is arg 6 and `position` is arg 7 for `MLIR_AIE`.
- `Runner` owns the 32 MiB host-only cache BO and exposes one-time
  `write_cache` / final `read_cache`; decode submits never sync it.
- `Runner::submit` patches source config word 9 (`SRC/CFG_TOKEN_POSITION`)
  into every group config block before upload.
- per-compute config words 32..41 carry attention head dim, window, max keys,
  cache base, scale/gain/eps bits, flags, and rows per cache object; source
  words 96..110 copy into config 32..46 with one 16-word vector store, and
  worker-derived group/compute/head/chain fields live at 51..54.
- `WaveKind` distinguishes matmul, preprocess, and attention waves; matmul
  waves are unchanged and cache patch kinds are reserved for the new chunks.
- The QKV matmul wave runs active-8 groups for D=512 (6 slabs x 8 slots x 64
  words) and active-4 groups for D=256 (12 half-width slabs x 8 slots x 32
  words). Both use the same rank-3 preprocess fill TAP with a runtime-patched
  inner wrap (`Train::preprocess_tap_wrap`); `Train::attention_host_upload`
  uploads the strided host-filled RoPE slab.
- The preprocess control block addresses only `g0` (config/input/output/cache/
  gain), `g4` (config/input/output/gain), and config+pad for the other six
  groups: 24 transfers instead of 64 per wave.
- Attention O and FFN down split output column tiles across all eight groups
  and both ring bands. The common geometry uses band 0 with two 16-column tiles
  and band 1 with one; optional band-1 overrides occupy config words 48..50
  (source words 112..114), and zero keeps the band-0 schedule. Q4_0 chained
  input computes `output_col_tiles / 4` at runtime via a shift and subtract
  loop so per-wave planner geometry remains dynamic without `__divsi3`.

Host overhead: the backend packs BF16 activations directly into train IO
spans and writes deferred outputs into their deferred buffers. `Train`
marks device-produced wave inputs with `wave_chained_input`, so the runner
skips host upload for those spans. The runner copies only the live 128-word
prefix of each group config object (source words 0..114).

Host helpers shared by the planner/backend live in `src/next/host/`:
`cache_layout.h` (partitioned row-interleaved cache geometry),
`attention_config.h` (config word packing), and `rope_table.h` (pair-split
BF16 cos/sin table generation). Device kernels live in
`src/next/npu/head_preprocess.aie.cc` and `attention_stream.aie.cc`.

## Compute-tile format overlay

The `mixed` Q4_0/Q6_K template keeps the worker, config copy, store epilogue,
attention/preprocess code and copy helpers resident and puts only the format
tile kernel in a fixed slot. The resident `.text` must stay below the slot and
the slot image at or below the slot capacity; `build.py` checks the slot entry
address, capacity, and encoded stream length.

- Tile-relative slot base `0x23000` (`0x3000` offset), capacity `0x1000`
  (4096 B), end `0x24000`.
- Per-compute overlay gate lock id 12 (hardware lock address
  `0x1F000 + 12*0x10 = 0x1F0C0`), initial value 0.
- Config flag source word 111 copies into per-compute config word 47 through
  the attention config vector copy. `Runner` patches source word 111 on each
  active group config of a matmul wave that receives an overlay chunk.
- The worker acquires the gate before dispatching a flagged wave; the last
  control packet in the encoded overlay stream writes 1 to the lock address.
  Every physical group receives a config and activation on the first matmul
  wave, including zero-active no-op configs on inactive FFN groups.
  The packet stream is sent per active group on the pinned `control_bcast`
  route (packet ID 2), so inactive groups do not accumulate stale releases.
- `Runner` tracks the resident format across submits. It inserts the encoded
  Q4_0 or Q6_K chunk before the first matmul wave whose format differs from the
  resident one, and emits it only when needed (two switches per E2B/A4B decode
  token). The `program` runtime buffer is loaded once at `Runner`
  construction; overlay templates replace the scalar position argument in the
  kernel ABI with that buffer because position is already patched into config.
- Non-overlay templates emit `kOverlayEnabled = 0` and retain the original
  five-argument control ABI.
