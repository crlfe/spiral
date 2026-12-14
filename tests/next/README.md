> Role: orientation. Current as of 2026-12-14. History: `git log -- tests/next/README.md`.

# `tests/next` tests

Integration tests and probes for the design in
[`../../src/next/npu`](../../src/next/npu). Run them from the repository root with the
NPU attached.

## Tests

- `smoke.py`: full dataflow with toy int32 compute;
  `--bcast auto|group|all`.
- `memory.py`: mmul-shaped transport bandwidth probe.
- `dynamic_dma.py`: mixed-size compute-pushed receives through
  `src/next/npu/dynamic_dma.py`; `--check` validates the generated IR without the
  NPU.
- `dynamic_sequence.py`: runtime config sequencing through `DynamicReceive`.
  One compiled shape runs several `(count, size)` pairs, including even, odd
  and multi-pair loops.
- `mmul.py`: simulate a list of mmul operations through the data flow with a
  vectorized bf16 multiply. The tile kernel is in `mmul_tile.aie.cc`, which is
  part of the JIT cache key via `source_files`. Weight tiles are read as
  wrapping bf16 values, with no dequantization; each compute tile accumulates
  a full output buffer. Workers read one config object from the first
  broadcast slot per operation and rely on the automatic `while(true)` for the
  next one. Each `--op` is one wave and its comma-separated members must fit
  together. Members use
  `[NAME:]ROWSxCOLS:QUANT[:LxC[@START]]`; repeat `--op` for later waves.
  `L > 1` is a placement/cost model: its numeric check covers the chain-end
  group's row subset, because the tile kernel has no cascade partial-sum path.
  Also
  supports `--bcast auto|group|all`, `--reps N`, `--early-return tile|zero|store`
  timing probes, `run_iters` timing, and total and logical-weight bandwidth.
  `--schedule auto|serial|split-ahead` selects the wave schedule. Auto, the
  default, uses split-ahead when the train has more than one wave. Split-ahead
  queues each wave's split (weight) fills before the previous wave's output
  drain is awaited; the broadcast still waits for the drain because it carries
  activations.
  Weight chunks use the largest of 1, 2, 4, or 8 tiles that fits the compute
  receive. Each row is packed as full objects plus one tail object, so an
  object never crosses a row tile; column tiles are exact and do not round to a
  quad. The tile kernel handles the pair and single tails inside one object.
  Without an explicit `LxC`, an op uses the grid with the least padded work
  per active group and shares its wave's groups. Each group splits its column
  band across the four computes, so a narrow op does not move the full group
  strip. `--tile-repeat N` calls the tile kernel N times per receive as a
  compute-cost probe; its result is not validated.
- `control.py`: pinned control-route check; `--run` reprograms a compute-tile
  program-memory slot. `--mlir-route` and `--mlir-pm` emit the two module
  variants.
- `chain.py`: runtime-configured east cascade chains.
- `planner.py`: planner for packing matmuls into cascade chains.
  `--algorithm online` scores one grid per matrix; `optimal` coordinate-searches
  every grid candidate. Column-band units pack by group count; placing them on
  the eight groups is left to a plan runner. Active scope also enforces the
  model's dependency edges, so a producer and consumer never share a wave.
  Consecutive waves form a train; `--waves-per-train` caps its length, and a
  `select` dependency (one that chooses the consumer's weights) always starts a
  new train. Reports padding, idle groups, buffer-rounded transport,
  group-count bandwidth, trains, and measured wave/stream fixed costs across
  model inventories and tile sets.
- `run_plan.py`: run a `planner.py` plan through the mmul harness. Each
  column-band unit becomes one `Mmul` op, each planner wave one mmul wave.
  Prints the plan estimate, then the measured wave time and traffic; `--wave`
  and `--limit-waves` select subsets, and `--schedule auto|serial|split-ahead`
  selects the wave schedule (auto is the default).
- `txn_train/`: train-level flat command assembled like
  [`txn_concat`](../poc/txn_concat/README.md), with a split-fill prologue and
  patched per-wave bcast/drain blocks. `build_chunks.py` emits the chunks and
  patch table; `run.py` builds and runs the C++ driver.
- `host/`: C++ `Runner` test against Q4_0 and Q6_K trains. `gen_case.py`
  emits deterministic fixtures; `src/next/build.py` emits the format-specific
  1x1 and 8x4 command templates; `run.py` runs one-wave and three-wave K-step
  trains, with the 8x4 cases leaving the last group idle. Numbers are in
  [`host/MEASUREMENTS.md`](host/MEASUREMENTS.md).

## Examples

```sh
python tests/next/smoke.py
python tests/next/smoke.py --bcast all
python tests/next/memory.py
python tests/next/dynamic_dma.py
python tests/next/dynamic_dma.py --check
python tests/next/dynamic_sequence.py
python tests/next/dynamic_sequence.py --check
python tests/next/mmul.py
python tests/next/mmul.py --op gate:1536x12288:q4_0 --op down:12288x1536:q4_0
python tests/next/mmul.py --op ffn_gate:2816x2112:q4_0:4x2
python tests/next/mmul.py --op ffn_down:704x2816:q4_0:1x4
python tests/next/mmul.py \
    --op down:704x2816:q4_0:1x4,gate:2048x512:q4_k:1x4
python tests/next/mmul.py --bcast group
python tests/next/mmul.py --reps 2
python tests/next/mmul.py --early-return tile
python tests/next/control.py --run
python tests/next/control.py --run --bcast all
python tests/next/chain.py
python tests/next/chain.py --mask 0x2A
python tests/next/planner.py --list-models
python tests/next/planner.py --list-tiles
python tests/next/planner.py --model gemma4_26b_a4b_q4_0 --grids
python tests/next/planner.py --model gemma4_26b_a4b_q4_0 --select
python tests/next/planner.py --model gemma4_26b_a4b_q4_0 --pack
python tests/next/planner.py --model gemma4_26b_a4b_q4_0 --pack --joint
python tests/next/planner.py --model gemma4_26b_a4b_q4_0 --pack --scope resident
python tests/next/planner.py --model gemma4_26b_a4b_q4_0 --pack --waves-per-train 64
python tests/next/run_plan.py --model gemma4_e2b_q4_0 --algorithm optimal
python tests/next/run_plan.py --model gemma4_e2b_q4_0 --wave 19
python tests/next/host/run.py
```

Each test inserts `src/next/npu` on `sys.path` itself; no environment setup beyond
`tools/env.sh` is required.
