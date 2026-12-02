> Role: orientation. What the bf16 multiply microbenchmarks measure and how to
> run them. Numbers: [`../MEASUREMENTS.md`](../MEASUREMENTS.md).

# bf16 multiply microkernels

Two probes, one question each:

- `mmul_support.py` — which `aie::mmul<M, K, N>` shapes AIE2P accelerates,
  exact and bfp16, and how many accumulator chains hide the latency.
- `mv.py` — the dedicated single-vector matvec on the same tile sizes, outside
  `aie::mmul`.
- `mv_tile.py` — the tile-oriented matvec: two weight rows per vmac, with one
  to four independent accumulators merged at the end.

Both hold operands in registers, time `--iters` calls with `event0`/`event1`,
and report cycles/call, MACs/cycle and a linearity check.

## Chain model

The AIE2P `vmac.f` is a 32-lane op with a ~3-cycle dependent latency.
`aie::accumulate` lowers to one `vmac.f` per K element into one accumulator, so
one chain costs about `3 * K` cycles regardless of M. Two independent
accumulators reach the issue cap of about two vmacs per three cycles, roughly
21 MACs/cycle when all 32 lanes are useful. A coefficient is one `vextbcst.16`
broadcast; a per-16-lane coefficient vector costs extra ops.

The two levers are therefore orthogonal:

- fill lanes: more output columns (N), or more than one K row per vmac;
- add independent accumulators: split K in two and add the partials once at
  the end.

The mmul probe hoists operand preparation out of a single-tile loop; the `_s8`
probes keep it in and show it hides behind the vmac chain. The matvec
coefficient build is on the critical path and does not hide, which is why the
`mv_tile` numbers change when the input is streamed.

`mv_tile.py` shows the tile result. With one input vector the coefficient
builds hoist, and a 64x16 tile with two rows per vmac and four chains reaches
~23 MACs/cycle. Streaming a ring of input vectors, one per K sweep, keeps the
builds in the loop; the same tile is then 8.8 MACs/cycle. The build, not the
vmac, is the limit. Loading a vector of inputs and extracting lanes was slower
(7.6 vs 8.8); the two broadcasts per row pair are the cost. Spend the four
accumulators on columns instead of K chains: the pair layout gives 17.9
MACs/cycle at 64 columns; an 80-column tile needs a fifth accumulator and
spills. The scalar `aie::mac(acc, w, x[r])` overload is better: one row x 32
columns per vmac, one broadcast per row shared across the column tiles. At 128
columns x one chain it reaches 24.0 MACs/cycle with four accumulators; 160
needs a fifth and slips to 23.2. Four 64x16 sweeps and the peeled 256-row
sweep both cost about 466 cycles, so the peeled loop recovers the 64-row cost
for the 256-row tile.
`--require-linear-input` rejects any probe with `inputs < iters`, selecting the
no-mask path; it is opt-in because a 256x16 tile at `iters=256` would need a
128 KiB input object, more than the compute tile's L1.

For the 256-row case the tool to reach for is source-level peeling:
`#include <aie_api/utils.hpp>` and
`aie::peeled_loop<MinIters, aie::loop_options{.peel_front = 2}>(count, body)`
(or `aie::pipelined_loop`, which also marks the main loop for the pipeliner).
It unrolls only the front/back iterations and leaves the middle as a rolled
hardware loop. The Chess-only `AIE_PEEL_PIPELINED_LOOP` macro is empty under
Peano, so use the `aie::` API.

The full-GEMV counterpart is `aie_kernels/linalg/mv_bf16.cc` upstream, not part
of this probe.

## Files

| file                  | role                                        |
| :-------------------- | :------------------------------------------ |
| `mmul_support.py`     | `aie::mmul` shape/chain driver              |
| `mmul_support.aie.cc` | one mmul shape in registers                 |
| `mv.py`               | single-vector matvec driver                 |
| `mv.aie.cc`           | dedicated matvec over one tile in registers |
| `mv_tile.py`          | row-pair tile matvec driver                 |
| `mv_tile.aie.cc`      | tile matvec, two rows per vmac, N chains    |

## Running

```sh
source tools/env.sh
python tests/bench/mul/mmul_support.py --list
python tests/bench/mul/mv.py --list
python tests/bench/mul/mv_tile.py --list
python tests/bench/mul/mv_tile.py --probe tile64x16_c4_in8 --json /tmp/mv.json
```

Compare within one boot; clocks are not locked. In these probes the input
vector is loop-invariant, so the per-coefficient broadcasts are hoisted out of
the timed loop. A real K loop pays one broadcast per K element per chain.
