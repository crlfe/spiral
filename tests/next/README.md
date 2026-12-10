# Next-Generation Swing Architecture

This design will eventually replace src/program and serve as the basis for an
integrated suite of tests and benchmarks. Part of this evolution is moving away
from the ObjectFifo abstraction and some terminology choices that proved to be
a problem in the previous design.

- Single fixed configuration of the NPU using low-level MLIR.
- Tests and benchmarks run simplified programs on that fixed configuration.
- Runtime programs overlap transfers and execution.
- Compute programs are built for the fixed configuration and loaded dynamically
  (see `control.py`).

## Files

- `design.py`: fixed topology, contexts, rings, and DMA programs.
- `pinned.py`: pinned switchbox and shim routing for the broadcast tree.
- `smoke.py`: dataflow smoke test; `--bcast group|all`.
- `memory.py`: mmul-shaped transport bandwidth probe.
- `chain.py`: runtime-configured east cascade chains.
- `control.py`: control-route check; `--run` reprograms a compute-tile PM slot.
  `--mlir-route` and `--mlir-pm` emit the two module variants.

## Broadcast paths

Per-group and global data broadcasts share a packet stream into each group's
MemTile broadcast ring, which fans the payload out to the four compute tiles.
Control packets bypass the ring on a separate switchbox lane and go directly
to each compute tile's `TileControl` port. This keeps slot/control traffic out
of the data buffers while keeping `--bcast group|all` available for both
planes.

## Cascade chains

East cascade edges connect group `g` to group `g+1` for each compute index.
`chain.py` carries the per-group chain mode in the broadcast object, so the
mask is runtime data rather than a compile-time choice. Chain ends write the
sum; non-writers leave the output ring untouched and the runtime sequence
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
