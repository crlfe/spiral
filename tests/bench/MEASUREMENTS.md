> Role: reference (numbers). Numbers for the standalone experiments under
> `tests/bench`. Production numbers:
> [`../../docs/measurements.md`](../../docs/measurements.md). Method, dataflow
> and caveats live in each experiment's README. History:
> `git log -- tests/bench/MEASUREMENTS.md`.

# Bench measurements

Standalone probes, not production kernels. The measurement configuration and
acceptance bar are in [`../../docs/measurements.md`](../../docs/measurements.md)
§ 1. Clocks are not locked, so compare within one boot.

## Copy loops and compiler flags

Standalone 64-byte copy, 16 KiB total (256 x 64 B), measured on the same part:

| C++ form / hand asm         |  cycles | bytes/cycle | kernel `.text` | program `.text` |
| :-------------------------- | ------: | ----------: | -------------: | --------------: |
| indexed, rolled             |    2313 |         7.1 |          176 B |           512 B |
| indexed, `unroll(enable)`   |     516 |        31.8 |          272 B |           608 B |
| indexed, `unroll_count(16)` |     441 |        37.2 |          320 B |           656 B |
| indexed, `unroll(full)`     |     263 |        62.3 |         1568 B |          1904 B |
| **pointer, no pragma**      | **266** |    **61.6** |      **208 B** |       **544 B** |
| pointer, `unroll_count(8)`  |     263 |        62.3 |          272 B |           560 B |
| indexed, manual 8x          |     670 |        24.5 |          576 B |           912 B |
| hand asm, 8-deep            |     271 |        60.5 |          436 B |           800 B |

The q4_0 counterexample: pointer increments on a recurrence-bound loop regress
2-4%. See [`../../docs/rejected.md`](../../docs/rejected.md).

`-O3` produced byte-identical objects and identical cycles; `-Os` grew `.text`
and was slower on large shapes. A fixed-shape 256x16 Q4_0 experiment reached
2316 cycles against 2204 for the existing schedule. The full list of neutral
`aie-*` flags is in [`../../docs/rejected.md`](../../docs/rejected.md).

## Next-design Q4_0 tile (`q4_0_tile.py`)

The next-design Q4_0 tile was refactored to share the accumulator clear and
compute the activation base once with a row stride, then specialized with a
compile-time `NEXT_TILES_PER_SLOT` so the chained-input path no longer pulls in
`__divsi3`. Measured 2026-12-20 on the attached NPU, `--tile-count 1
--max-col-tiles 16 --iterations 16 --repeat 3 --define=NEXT_TILES_PER_SLOT=4`;
cycles are from the trace, `.text` and stack from the compiled kernel.

| rows | before cycles | after cycles | before weights/cyc | after weights/cyc |
| ---: | ------------: | -----------: | -----------------: | ----------------: |
|    1 |           476 |          454 |              2.151 |             2.256 |
|    4 |          1173 |         1056 |              3.492 |             3.879 |

The single-row path keeps the fused dequant/MAC recurrence and the four-row
path reuses one unpacked tile; both got smaller and faster. Kernel stack
dropped from 4544 B to 4032 B. `-Os` cut the object to 3216 B but slowed the
four-row path to 1216 cycles, so it was rejected in favor of the source
refactor.

## bf16 mmul shapes (`mul/mmul_support.py`)

One compute tile, operands held in registers, 256 `mac` iterations; measured
2026-11-25. `chains` is the number of independent accumulators; the fused Q4_0
kernel uses two, for two adjacent column tiles.

| shape         | chains | cycles/call | MACs/cycle |
| :------------ | -----: | ----------: | ---------: |
| `4x8x8`       |      1 |        24.0 |       10.7 |
| `4x8x8`       |      2 |        24.0 |       21.3 |
| `8x8x4`       |      1 |        24.0 |       10.7 |
| `8x8x4`       |      2 |        24.0 |       21.3 |
| `4x8x4`       |      1 |        24.0 |        5.3 |
| `8x8x8`       |      1 |        24.0 |       21.3 |
| `8x8x8`       |      2 |        41.1 |       24.9 |
| `8x8x8` bfp16 |      1 |         3.0 |      169.8 |
| `4x8x8` bfp16 |      1 |         3.0 |       84.9 |
| `8x8x8` bfp16 |      2 |         3.0 |      339.6 |

Every exact bf16 shape on AIE2P is emulated from vector multiply-adds: the
`4x8x8` and `8x8x4` specializations in `aie2p/emulated_mmul_intrinsics.hpp`
both expand to eight `vmac`-style operations per call, so shape alone does not
change throughput. The current Q4_0 kernel already runs two chains and is at
the 21.3 MACs/cycle rate; `8x8x8` with four chains only adds 17%. The bfp16 rows
use `mac_8x8_8x8T` and are ~8x faster, but they are the relaxed path: relative
error against the exact shape is 7.0e-3 (`8x8x8`), 8.6e-3 (`4x8x8`) and
8.9e-3 (`8x8x8`, two chains) on full-mantissa operands. Because the operands
stay in registers, the bfp16 rows exclude the per-tile conversion a fused
kernel would pay; treat them as an upper bound.

The single-tile probe lets the compiler hoist the emulated mmul's operand
preparation: the 4x8x8 disassembly has the `vshuffle`/`vextbcst`/`vmov bmll`
before `event #0`, leaving only the eight `vmac.f` in the timed loop. Streaming
eight tiles (`_s8`) keeps that preparation in the loop. Measured 2026-12-02, it
costs 24.06 and 25.06 cycles/call for 4x8x8 one and two chains, against 24.14
and 24.17 hoisted, and 26.06 for 8x8x8 one chain against 24.15. The compiler
overlaps the preparation with the vmac chain, so the mmul recurrence numbers
are not materially optimistic: within ~4% for 4x8x8, ~8% for 8x8x8.

### Dedicated matrix-vector (`mul/mv.py`)

One input vector against an M x K bf16 weight tile, with no `aie::mmul`: the
tile is held column-major in registers and `aie::accumulate` folds the K
reduction into a 32-lane accumulator. Rows past M and columns past K are zero.
The accumulator is 32 lanes because that is the narrowest bf16 MAC that runs at
full width; only the first M lanes are useful. Measured 2026-12-01, `--iters
256`, one tile, operands in registers; the linearity check is exact. The
`4x8x8` rows re-ran in the same boot at 24.0 cycles to keep the comparison
within one clock setting.

| shape (M x K) | cycles/call | MACs/cycle |
| :------------ | ----------: | ---------: |
| `8x8`         |        24.1 |       2.65 |
| `4x8`         |        24.1 |       1.33 |
| `8x4`         |        12.1 |       2.66 |

Dropping from four vectors to one does not improve throughput. `8x8` costs the
same 24 cycles as one `4x8x8` mmul chain because K=8 is still eight dependent
32-lane macs; it just fills 8 of the 32 lanes instead of four tokens' worth of
work, so MACs/cycle falls 4x. Per token the one-chain `4x8x8` mmul is also 2.66
MACs/cycle (10.65 / 4), so the dedicated path ties it rather than beating it.
Only `8x4` halves the cycles, because K=4 halves the reduction. A 64-lane
hand-rolled form (one `mul_elem_64` plus a three-level shuffle/transpose tree)
measured 59-67 cycles/call and lost, so the `aie::accumulate` form is the
reference.

### Tile matvec (`mul/mv_tile.py`)

Two consecutive weight rows per 32-lane vmac (2 K rows x 16 columns), with one
to four independent accumulators merged at the end. Measured 2026-12-02,
`--iters 256`, ones check exact. With one input vector the coefficient builds
are loop-invariant and hoist. Streaming a ring of eight input vectors, one per
K sweep, keeps them in the loop; that is the realistic decode case.

| tile / structure             | input   | chains | cycles/call | MACs/cycle |
| :--------------------------- | :------ | -----: | ----------: | ---------: |
| `64x16`                      | hoisted |      1 |       101.8 |      10.06 |
| `64x16`                      | hoisted |      2 |        50.8 |      20.16 |
| `64x16`                      | hoisted |      4 |        43.8 |      23.37 |
| `64x16`                      | ring    |      1 |       131.2 |       7.81 |
| `64x16`                      | ring    |      2 |       124.2 |       8.24 |
| `64x16`                      | ring    |      4 |       116.3 |       8.81 |
| `64x16`, peeled              | ring    |      4 |       127.2 |       8.05 |
| `256x16`, four 64-row chunks | ring    |      4 |       596.1 |       6.87 |
| `256x16`, peeled             | ring    |      4 |       468.2 |       8.75 |
| `256x16`, pipelined          | ring    |      4 |       468.2 |       8.75 |

The coefficient build, not the vmac, is the limit once it cannot hoist: the
`64x16` tile falls from 23.4 to 8.8 MACs/cycle. The streamed disassembly has two
`vbcst.16` plus a half-register merge per vmac, about four issue ops per vmac,
and each of the four chains needs its own coefficients. The streamed `4x8x8`
mmul has about ten preparation ops per eight vmacs and shares the input
preparation across its two chains, so it fits in the vmac latency slots; the
matvec does not. Loading eight inputs at once and extracting lanes for the
coefficients was slower still: 7.57 MACs/cycle against 8.81 with scalar loads.
The two broadcasts per row pair, not the input load, are the cost.
Four `64x16` sweeps (4 x 116.3 = 465.2) and the peeled
256-row sweep (468.2) are within 1%, so peeling recovers the 64-row cost for
the 256-row tile. The chunked 256-row loop takes 596 cycles because its runtime
chunk index adds address work; the pipelined variant ties peeled, so the
pipelining hints do not change Peano's schedule. A monolithic 256-row unroll
needs a 20 KiB stack and fails the link. The peeling API is
`aie::peeled_loop` / `aie::pipelined_loop` in [`mul/README.md`](mul/README.md).

The coefficient build amortizes over output columns, not over K chains.
Spending the four available accumulators on four 16-column tiles (64 columns,
one chain) instead of four K chains (16 columns) raises the tile from 8.8 to
17.9 MACs/cycle:

| columns | chains | accumulators | cycles/call | MACs/cycle |
| ------: | -----: | -----------: | ----------: | ---------: |
|      16 |      4 |            4 |       116.3 |       8.81 |
|      32 |      1 |            2 |       166.5 |      12.30 |
|      32 |      2 |            4 |       141.5 |      14.47 |
|      32 |      4 |            8 |       391.7 |       5.23 |
|      48 |      1 |            3 |       199.8 |      15.38 |
|      64 |      1 |            4 |       229.0 |      17.88 |
|      80 |      1 |            5 |       301.2 |      17.00 |

The 80-column row is peeled; the chunked form needs a 9.9 KiB stack and fails
the 8 KiB limit. The 32-column, four-chain row has eight accumulators, spills,
and falls to 5.2 MACs/cycle, so the limit is the accumulator file, not the
column count. The pair layout plateaus at 64 columns: 17.9 MACs/cycle, 76% of
the 23.4 hoisted ceiling.

`aie::mac` also has a scalar overload. Broadcasting `x[r]` to 32 lanes lets one
vmac cover one K row x 32 columns, which removes the two-broadcast coefficient
and the 16-lane merge. This is the better layout and scales further:

| columns | chains | accumulators | cycles/call | MACs/cycle |
| ------: | -----: | -----------: | ----------: | ---------: |
|      32 |      1 |            1 |       214.0 |       9.57 |
|      32 |      2 |            2 |       134.4 |      15.23 |
|      32 |      4 |            4 |       140.5 |      14.58 |
|      64 |      1 |            2 |       234.0 |      17.50 |
|      64 |      2 |            4 |       199.0 |      20.59 |
|      96 |      1 |            3 |       306.0 |      20.08 |
|     128 |      1 |            4 |       341.0 |      24.02 |
|     160 |      1 |            5 |       441.0 |      23.22 |

At 32 columns the scalar form is 15.2 MACs/cycle against 14.5 for the pair
form, and it does not spill at four chains. At 128 columns x one chain it uses
four accumulators and reaches 24.0 MACs/cycle, above the pair layout's 23.4
hoisted ceiling. A fifth accumulator at 160 columns slips to 23.2; 192 and
above fail. The scalar layout's plateau is therefore 128 columns / ~24
MACs/cycle.

The exact ceiling for a 2972-token E2B prompt (~6.7T MACs) is ~5.5 s at
21.3 MACs/cycle across 32 tiles; measured NPU prefill is 8.1 s, so the remaining
exact-kernel headroom is roughly 1.5x.

The same flag also compiles the existing fused Q4_0 kernel unchanged
(`QUANTS_KERNEL_FLAGS=-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16=1`), which
answers the practical question. Measured 2026-11-25:

| shape   | exact cycles | bfp16 cycles | ratio | bfp16 error |
| :------ | -----------: | -----------: | ----: | ----------: |
| 256x64  |         7883 |         6523 | 1.21x | max abs 4.1 |
| 512x64  |        16052 |        13278 | 1.21x | max abs 7.5 |
| 1024x64 |        31733 |        26236 | 1.21x | max abs 8.6 |
| 256x128 |        15922 |        13149 | 1.21x | max abs 5.9 |

All four fail the exact tolerance by ~0.8% relative. The fused kernel gains only
1.2x, not the 8x of the raw recurrence: the mmul is roughly a quarter of the
kernel and the dequant dominates. The bfp16 path is therefore not a prefill
lever, and the useful direction is to reuse the dequantized weight tile across
more row groups.

### Q4_0 N-major scalar fused mmul (`mmul_q4_0.py`)

The probes dequantize one Q4_0 K row into 32 bf16 output columns and apply it
to four activation rows with the scalar form of `aie::mac`, so no input
broadcast is built. `fused_64x32` reads one N-major 64x32 tile;
`fused_pair_64x16` reads two independent 64x16 tiles and joins them into one
32-lane row, with a 16-column tail that keeps only the low half. Sixteen
activation rows are processed as four four-row groups. The `_pipe` probes run
the K sweep through `aie::pipelined_loop` instead of fully unrolling it.
Measured 2026-12-02, best of three, each probe in its own process. Tctl
40-77 C, fans 0 RPM.

| probe                   | shape | cycles | cycles/group | equiv. weights/cycle | kernel `.text` |  stack |
| :---------------------- | :---- | -----: | -----------: | -------------------: | -------------: | -----: |
| `fused_64x32`           | 64x32 |   3562 |        890.5 |                 2.30 |         5872 B | 1536 B |
| `fused_64x32_pipe`      | 64x32 |   3718 |        929.5 |                 2.20 |         1552 B | 1152 B |
| `fused_pair_64x16`      | 64x32 |   3846 |        961.5 |                 2.13 |         6752 B | 4352 B |
| `fused_pair_64x16_pipe` | 64x32 |   4078 |       1019.5 |                 2.01 |         1616 B | 1152 B |
| `fused_pair_64x16`      | 64x16 |   3326 |        831.5 |                 1.23 |         6000 B | 2432 B |
| `fused_pair_64x16_pipe` | 64x16 |   3682 |        920.5 |                 1.11 |         1488 B |  896 B |

Equivalent weights/cycle counts the four dequantized chunks
(`4 * rows * cols / cycles`), matching the production invocation. Production
q4_0 does the same amount of work per invocation (four 64-row chunks x four
tokens): 4065 cycles at 256x32 and 1985 at 256x16, see
[`../../docs/measurements.md`](../../docs/measurements.md) § 4. The unrolled
32-column scalar probe is 12.4% fewer cycles (2.30 against 2.015
weights/cycle); its pipelined form costs 4.4% more cycles but is still 8.5%
ahead of production. The two-tile pair is 5.4% fewer unrolled and 0.3% more
pipelined, effectively tied. The 16-column tail is 67.6% more unrolled and
85.5% more pipelined; half of each 32-lane vmac is idle.

The pipelined K sweep cuts kernel `.text` 3.8-4.2x and the stack frame
1.3-3.8x for a 4.4-10.7% cycle cost. At 1552 B the 64x32 pipelined probe is
0.42x the production q4_0 function (3680 B at 256x32, 3456 B at 256x16 in the
same object build); the canonical linked figure for 256x64 is 4048 B.

Loop-option sweep, `front,back,preamble` (`--peel`), same work per row:

| peel        | 64x32 fused cycles | `.text` | 64x32 pair cycles | `.text` | 64x16 tail cycles | `.text` |
| :---------- | -----------------: | ------: | ----------------: | ------: | ----------------: | ------: |
| `0,0,0`     |               3836 |  1408 B |              4116 |  1488 B |              3804 |  1344 B |
| `1,0,0`     |               3718 |  1552 B |              4078 |  1616 B |              3682 |  1488 B |
| `2,0,0`     |               4042 |  1664 B |              4370 |  1856 B |              4146 |  1616 B |
| `2,1,0`     |               3936 |  1760 B |              3990 |  1872 B |              3910 |  1744 B |
| `4,2,0`     |               3930 |  2240 B |              4204 |  2432 B |              3950 |  2256 B |
| `2,1,1`     |               3936 |  1760 B |                 - |       - |                 - |       - |
| `2,1,-1`    |               5904 |  1760 B |                 - |       - |                 - |       - |

`0,0,0` gives the smallest text; `1,0,0` is the best balanced setting and is
what the `_pipe` probes use. `preamble_offset=1` did not change text or cycles
on the 64x32 fused probe; `-1` left the size unchanged but cost 50% cycles.

Running several shapes in one invocation can carry trace intervals from the
previous program, so each row above was measured in a separate process.

## Tile flow bandwidth (`tile/flow.py`)

Dataflow only: the toy kernel accumulates and cascades but does no dequant or
mmul, so these are ceilings for the transport, not matmul times. bf16 weights,
4096-element band, 16 KiB float32 accumulator, 8 KiB output, 2/2/2 depths;
measured 2026-11-28. `--rows/--cols` derive the band counts and plan the chain
length. The band and output object are fixed, so only `L` is free; the planner
picks the uniform chain with the smallest padded weight matrix (ties toward the
shorter chain). Padded rows are a multiple of `256 L`, padded cols a multiple
of `16384 / L`. Method and buffers: [`tile/README.md`](tile/README.md).

| shape (rows x cols) | chain `L` | effective rows x cols | weight MB/pass | total GB/s | useful weight GB/s |
| :------------------ | --------: | :-------------------- | -------------: | ---------: | -----------------: |
| 512 x 2048          |         2 | 512 x 8192            |            8.4 |       48.4 |               11.8 |
| 704 x 2816          |         4 | 1024 x 4096           |            8.4 |       48.7 |               22.7 |
| 1536 x 12288        |         1 | 1536 x 16384          |           50.3 |       59.7 |               44.3 |
| 12288 x 1536        |         8 | 12288 x 2048          |           50.3 |       59.2 |               44.2 |

The total includes padded traffic; the weight figure counts only the unpadded
matrix. Weights are 98.5-99.5% of the moved bytes, so the total tracks the
weight stream. The two 50 MB passes reach ~59 GB/s, in line with the 62 GB/s
estimate for 28 KiB weight objects. Planning halves the 704 x 2816 padding
(4.23x to 2.12x) and takes its useful weight rate from 12.5 to 22.7 GB/s;
512 x 2048 stays at 4x because the band covers 8192 cols at `L=2` and the shape
is only 1M elements. Tctl ran 42.0 to 81.5 C over the four runs, fans 0 RPM
throughout.

## Streamed weight path (`tile/flow.py --weight-stream`)

Same dataflow and toy kernel as the table above, but weights move as 2048 B L1
blocks through depth-2 staging; a tile that straddles a block boundary is
assembled in a 2304 B carry, and the group's MemTile splits one 8192 B object
into the four compute blocks. Idle groups get `col_tiles = 0`, so a matrix
smaller than the group span does not pad columns. These transport-only numbers
were measured 2026-11-30 with the toy marker kernel, before the real mmul
replaced it, under the earlier 8-token/32-col-tile geometry, `--reps 8`,
warmup 5, 20 iterations. Tctl 32.5 to 73.6 C, fans 0 RPM.

All streamed rows below use the static host described in
[`tile/README.md`](tile/README.md) § Reconfiguration boundary and benchmark
scope: one design per shape with exact buffers. Host ctrlcode generation, the
~3 ms reconfiguration, and fixed-max buffer pressure are excluded; these are
NPU kernel/dataflow times, not production end-to-end.

| shape (rows x cols) | active groups | weight MB/pass | total GB/s | useful weight GB/s |
| :------------------ | ------------: | -------------: | ---------: | -----------------: |
| 512 x 2048          |             1 |           0.59 |       17.5 |               10.9 |
| 704 x 2816          |             2 |           1.23 |       19.9 |               13.7 |
| 1536 x 12288        |             6 |          10.62 |       50.6 |               48.4 |
| 12288 x 1536        |             1 |          10.62 |       17.1 |               14.5 |

The 2304 B tile is the exact q4_0 size for 256 rows x 16 cols, so 1536 x 12288
moves its unpadded 10.62 MB. The rate follows the number of groups filling in
parallel: six groups reached 50.6 GB/s, close to the tiled 59.7 GB/s, while
12288 x 1536 had one active group and 48 row bands and pushed the same 10.62 MB
through a single MemTile path at 17.1 GB/s.

### Real Q4_0 kernel, variable chain

The stream runs four tokens, the mmul's M width, so `flow_stream.cc` makes one
`unpack_mmul<256, 16>` call per assembled tile. The default band is now 2048
elements (8 KiB accumulator, 4 KiB output), so a group spans 2048 columns. A
uniform chain splits the rows: group `g` has chain position `g % L` and column
group `g // L`, and the f32 cascade sums the row chunks. The planner estimates
a pass as the larger of the per-compute tile work and the weight stream and
picks the chain that minimises it, with padded rows and then the longer chain
as tie-breaks. It may pack more than one column band; each band carries only
its live 64-column tiles, so a partial last band has no column padding.
`--row-tiles 2` keeps two 256-row bands per input object and the full/tail
acquires keep the weight rows exact.
Measured 2026-11-30, `--reps 8`, warmup 5, 20 iterations; Tctl 46.2 to 88.9 C,
fans reached 2639 RPM. Time is the device average divided by `reps`.

| shape (rows x cols) | chain | active groups | us/pass | cycles/tile | weights/cycle |
| :------------------ | ----: | ------------: | ------: | ----------: | ------------: |
| 512 x 2048          |     2 |             2 |    56.2 |        3158 |          1.30 |
| 704 x 2816          |     4 |             8 |    61.0 |        3430 |          0.82 |
| 1536 x 12288        |     1 |             6 |   244.1 |        2289 |          1.79 |
| 12288 x 1536        |     8 |             8 |   218.6 |        2733 |          1.50 |

`cycles/tile` is one 256x16 tile against one row tile of four tokens;
`weights/cycle` is per compute tile, against the production 2.078.

The chain is the big lever. 12288 x 1536 with `L = 8` turns the one-group,
48-row-band case into one chain of eight groups over six bands: 1396.7 to
218.6 us, now 48 GB/s and weight-bound. 512 x 2048 with `L = 2` halves the
per-compute row bands with no row padding, 95.1 to 56.2 us. 704 x 2816 with
`L = 4` pads 704 rows to 1024 (1.64 MB/pass for 1.12 MB useful, 1.47x) but
uses all eight groups, 141.7 to 61.0 us; `--reduce-mask 0` forces `L = 1`,
which keeps 768 rows but takes 128.2 us. 1536 x 12288 was measured at `L = 1`
inside one column band at 244.1 us; after per-band tile counts the planner
selects `L = 2`, and a 2026-12-03 re-run measured 248.9 us/pass and 42.7 GB/s
useful, within noise. The two small shapes are near a quarter of the peak,
where the per-call and cascade overhead dominate; their per-compute rate is
0.8-1.3, while the large shapes reach 1.5-1.8 weights/cycle.

### Multi-column-band Q4_0 shapes

Shapes wider than one band now run as multiple bands with only the live
64-column tiles in the last band, so there is no column padding. The
21504-column examples are the Gemma 4 31B FFN pair from
[`tile/sizes.md`](tile/sizes.md), which the earlier one-band planner rejected.
Measured 2026-12-03 in one boot, `--reps 8`, warmup 5, 20 iterations; Tctl
62.2-78.4 C, fans 2588-2623 RPM.

| shape (rows x cols) | chain | col bands | effective rows x cols | weight MB/pass | total GB/s | useful weight GB/s |
| :------------------ | ----: | --------: | :-------------------- | -------------: | ---------: | -----------------: |
| 5376 x 21504        |     2 |         3 | 5632 x 21504          |           68.1 |       51.8 |               48.9 |
| 21504 x 5376        |     4 |         2 | 21504 x 5376          |           65.4 |       49.3 |               48.5 |
| 5376 x 262144       |     1 |         8 | 5376 x 262144         |          792.7 |       59.1 |               58.7 |

The last row uses `--accum-bytes 16384` (16 KiB accumulator, 8 KiB output), so
the head fits in eight bands and one dispatch; it was measured 2026-12-03 with
the same settings, Tctl 41.0-50.6 C, fans 0 RPM.

The 55 GB/s production memory ceiling is 94B q4_0 weights/s (2.078
weights/cycle per core). The wide shapes reach 48.5-48.9 GB/s useful, or
88-89% of that ceiling and about 92% of the 94B estimate. Total moved bytes
run at 49.3-51.8 GB/s; the remaining gap is the 5376-row shape's row padding
(5632 rows, 4.8%) and the small last band on the 21504-row orientation, not
column padding. For context the two existing 50 MB passes reach 43.2 GB/s
useful on 1536 x 12288 and 51.8 GB/s on 12288 x 1536, so the wide shapes sit
between them.

At the default 8 KiB band the 31B tied head is 16 bands, over the nine-band
submission limit, so it splits into two 8-band chunks with `--col-start 0` and
`--col-start 131072`. Those measure 59.5 GB/s useful and 60.1 GB/s total. The
16 KiB band halves it to eight bands and runs the whole head in one dispatch
at 58.7/59.1 GB/s, within 2% of the chunked form and without the chunk
boundary.

The 16 KiB band is shape-specific. It removes all padding on the two 21504
shapes (65.0 MB/pass) but drops them to 40.6 and 39.3 GB/s useful because the
larger band leaves fewer active groups. Keep the 8 KiB band for those shapes
and use 16 KiB for the head.

### Fixed-max input object

The probe sizes `row_tiles` and `input_bytes` per shape. A fixed
`row_tiles = 8` with a 16 KiB input object uses 55,592 B of L1 (2.75 KiB stack)
and measured equal or faster than the exact-size object in paired runs. Useful
weight GB/s, 2026-12-03, same settings, one hot batch; Tctl 60.9-64.4 C, fans
2616-4227 RPM:

| shape        | exact | max `row_tiles=8` |
| :----------- | ----: | ----------------: |
| 512 x 2048   |  10.4 |              10.9 |
| 704 x 2816   |  17.6 |              17.7 |
| 1536 x 12288 |  42.6 |              43.2 |
| 12288 x 1536 |  52.9 |              53.8 |
| head chunk 0 |  54.9 |              58.4 |
| head chunk 1 |  58.6 |              59.5 |

The fixed max removes the per-shape input capacity and the need to make
`row_tiles` dynamic; production can fix it at 8.

### 64x16 stream

`--tile-rows 64` uses one 64-row record pair (576 B) per weight tile and eight
64-row input bands per 4 KiB object. Measured 2026-12-03, `--reps 8`, warmup
5-10, 20-30 iterations; Tctl about 77-97 C, fans 2600-3300 RPM. Useful weight
GB/s:

| shape      | 256x16 | 64x16 | 64x16 chain |
| :--------- | -----: | ----: | ----------: |
| 512x2048   |   10.2 |  15.7 |           8 |
| 704x2816   |   19.2 |  21.7 |           8 |
| 1536x12288 |   42.7 |  45.7 |           8 |
| 12288x1536 |   48.5 |  49.7 |           8 |
| 5376x21504 |   48.9 |  55.6 |           4 |
| 21504x5376 |   48.5 |  56.9 |           8 |
| 2816x1408  |   29.3 |  33.7 |           8 |
| 2816x2112  |   30.7 |  39.6 |           8 |
| 2112x2816  |   25.3 |  36.7 |           8 |

The last three rows are the Gemma 4 26B FFN Q4_0 shapes; 704x2816 is also a
26B expert tensor. The 64x16 column uses live-row packing. The 2112-row
`ffn_down` is exact at 64 rows and rounds to 2304 rows at 256 rows; the
2816-row tensors are exact at both tile heights, so the 64x16 win there comes
from tile granularity, not row padding. The 26B head is `Q6_K`, so it stays on
the 256-row path.

The 256x16 column predates live-row packing, so it is conservative: the
256-row path now drops the tail too. A clean A/B on 704x2816 gives 451 us with
the tail and 490 us without, and 2112x2816 is a tie (1059/1061 us).

### Row-tail packing

The padded row tail is not packed. `live_row_bands` maps `rows` to the number
of live `tile_rows` bands per chain position, and each group's config carries
its own full and tail input-object counts. Input and weight taps move only
the live bands; a chain position that lies entirely past the live rows gets no
fill, still runs the zero/reduce step and forwards its (zero) partial sum.
`--no-row-tail` restores the old full-padding layout for A/B.

Same boot, alternating tail/full, `--reps 8`, warmup 10, 30 iterations, Tctl
82-86 C: 704x2816 406/423 us, 2816x1408 516/547 us, 2112x2816 735/833 us, and
the 256-row 704x2816 451/490 us. The 256-row 2112x2816 is a tie (1059/1061
us) even though it moves 25% fewer weight bytes.

The 64-row dequant body is 3280 B of `.text` with a 4160 B stack frame; the
256-row `unpack_mmul` body in the same build is 3200 B with a 2688 B stack
frame. The whole `flow_stream.o` is 4172 B against 4160 B (+12 B), so the finer
tile costs 1.5 KiB of stack, not text.

On 704x2816, forcing `L=4` gives 768 padded rows. Its first run was 22.3 GB/s
against 20.5 for `L=8`, but three interleaved A/B pairs gave overlapping means
and only a slightly lower `L=4` minimum, so the difference is inside run noise.
The planner is left unchanged: row padding alone does not decide the chain.
The 512x2048 row is overhead-bound and noisy. `64x32` is not implemented; the
offline comparison says it has identical padding to `64x16`, so its only
advantage would be half the tile count at twice the tile size.

The stream kernel adds 768 B of `.text`; the `unpack_mmul` body is 3200 B and
the whole compute-tile program is 6368-6432 B (38.9-39.3% of the 16 KiB program
memory). The stack frame is 2752 B; L1 is 31,016 B and the MemTile estimate
40,960 B.

## Program-memory slots

Two experiments answer one question in two halves. `overlay/` measures the
transport cost on a synthetic slot; `slots/` runs the real Q4_0/Q6_K tails and
checks correctness. The synthetic transport is useful, but it is not evidence
that a write can land while a real tail executes: the real tail crosses
instruction lines and the concurrent write hangs. The safe reload point is a
lock wait, with no core disable or reset.

### Transport (`overlay/overlay.py`)

Diagnostic build, 2026-11-28, all 32 compute tiles running a synthetic A/B slot
workload, 8 KiB fixed + 2 x 4 KiB slots, `--writes 4 --reps 8`. Each phase
releases one slot, writes the other while the first executes, and drains the
instrumented tile. Phase time is one host dispatch; it includes the write and
the drain wait, so a write shorter than the phase is hidden in this synthetic
bench. `--iters 0` is the raw transport cost with an empty slot body. Method and
layout: [`overlay/README.md`](overlay/README.md).

Against the production mmul times in
[`../../docs/measurements.md`](../../docs/measurements.md) § 3, the ~24 us
broadcast write work is below even the smallest measured call (Q4_0 1536x512,
71-79 us), while the ~647 us blockwrite marginal is larger than every single
mmul in that table (71-280 us). For the synthetic slot the broadcast is cheap
enough to sit at a lock boundary; it is not a concurrent real-tail write. The
production swap is placed while the worker waits on its config/go lock, and no
core disable is needed. The table is transport time only; "fits" does not mean
"safe during execution". The table uses the conservative four-copy measurement;
a single 4 KiB switch is about 6 us.

| production mmul     | kernel us | broadcast ~24 us | blockwrite ~647 us |
| :------------------ | --------: | :--------------- | :----------------- |
| Q4_0 1536x512       |     71-79 | fits             | does not fit       |
| Q4_0 2048x2048      |   103-113 | fits             | does not fit       |
| Q6_K 2048x2048      |   127-151 | fits             | does not fit       |
| Q6_K 1536x6144      |   210-230 | fits             | does not fit       |
| Q4_0 1536x12288     |   267-280 | fits             | does not fit       |
| 12288x1536, 10.6 MB |     299.7 | fits             | does not fit       |

| slot iterations | phase ~us | control us | broadcast us | blockwrite us |
| --------------: | --------: | ---------: | -----------: | ------------: |
|               0 |       ~48 |       47.8 |         71.4 |         694.9 |
|            1024 |       524 |      524.0 |        534.2 |         646.2 |
|            4096 |      1939 |     1938.8 |       1962.5 |        1941.1 |

Raw blockwrite is 1.36 us/KiB, consistent with the PoC. Broadcast carries
16 KiB of host fill and 24,576 bytes on the wire for 512 KiB of PM writes; it
costs ~24 us over the dispatch floor. At a 524 us synthetic phase the broadcast
write is hidden (+10 us, within spread) while blockwrite is still write-bound
(+122 us). At 1.9 ms blockwrite is hidden for the synthetic slot; the broadcast
still pays its ~24 us stream startup, and both are within ~1.2% of control.
Tctl ran 44-65 C over the short bursts, fans near 2590/2415 RPM; these are not
soaked numbers. The bench does not read a core cycle counter because the
installed Peano runtime has no `get_cycles()` definition, so the long phase
bounds a stall to the 1-2% phase-time noise rather than reporting cycles.

### Real tails (`slots/`, `src/quants`)

The slots demo keeps our own 528 B resident and the real `src/quants` tails:
Q4_0 3216 B and Q6_K 3856 B, both inside 4 KiB. The kept array demo streams a
4096 B weight object per stage (one format at offset 0, zero-padded), builds
both formats for both slot bases, and alternates `A:Q4`, `B:Q6`, `A:Q6`,
`B:Q4` on 32 tiles. Max abs errors are 0.000153, 0.000000, 0.000000 and
0.000153. The raw `overlay_blocks.py` tails do not fit the 4 KiB slot, so the
slot uses the split tails above; their sizes are in
[`../poc/overlay.md`](../poc/overlay.md). Method and dataflow:
[`slots/README.md`](slots/README.md).

Loading the inactive slot while the real mmul executes is not safe here: the
packetized control write to the inactive slot hangs the active mmul, and a
single tile reproduces it. Preloading the first pair and writing only the
later stages (`OVERLAP=2`) still hangs. A control write to scratch during the
mmul completes, so the hang is specific to the slot region. The earlier
combined-weight packet cost (about 5 us over the control floor) is consistent
with the write being serialized after the mmul, not hidden under it.

The PoC disassembly explains why the counter-loop case passed: the unexpanded
loop fits one 64-byte instruction line; the first expanded loop crosses two
and the write hangs. The safe form is to write the inactive slot while the
worker is blocked on a lock; no core disable or reset is needed.

## Packetized dataflow (`packets/`)

Diagnostic build, 2026-11-28, one column with four compute tiles, weights on a
circuit shim MM2S channel, inputs/config packet-switched on the second channel,
and one broadcast slot-control rule sharing that second channel. The compute is
a copy kernel, so the absolute rate is not a matmul result; the comparison is
packetized input against the same topology with a circuit input. Channel map
and design: [`packets/README.md`](packets/README.md).

| columns | mode    | reps | avg us | host MB | host GB/s |
| ------: | :------ | ---: | -----: | ------: | --------: |
|       1 | packet  |  128 |  821.3 |    6.82 |       8.3 |
|       1 | circuit |  128 |  814.4 |    6.82 |       8.4 |
|       8 | packet  |   16 |  392.9 |    6.82 |      17.3 |
|       8 | circuit |   16 |  395.3 |    6.82 |      17.2 |

That is 1.01x at one column and 0.99x at eight columns: the packetized input
does not cost measurable bandwidth at full width. At one column and 32 reps the
comparison is 1.20x because the call is short enough that packet setup matters;
the sustained stream hides it. The absolute rate is a copy-kernel rate, not a
matmul. Tctl ran 32.6-34.1 C for the one-column runs and 39.5-40.8 C for the
eight-column runs, fans 0 RPM.

The real Q4_0 mmul consumer verifies through the packetized input: 29.6 us
packet vs 34.5 us circuit, launch-bound, Tctl 39.4-41.5 C, fans 0 RPM.

The one-column broadcast control write is verified separately: 16 maskpolls,
626.5 us for the full design dispatch. Eight columns use eight control streams;
128 maskpolls pass in 2650.1 us, with Tctl at 42.4 C and fans 0 RPM. The eight
streams cost about 2.65 ms together; the dispatches share the CP and the host
launch, so this is the whole-array switch cost.

## float16 scale probes

One core, 32 iterations. `vals/iter` differs between probes; compare per-value
ratios, not raw cycles. Re-measured 2026-11-18.

| probe                              | cycles | vals/iter | cyc/iter | error           |
| :--------------------------------- | -----: | --------: | -------: | :-------------- |
| `float16_packed16_split_bf16`      |    904 |        32 |     28.2 | 9.8e-4 relative |
| `float16_expadd_split_bf16_flush`  |   1387 |        32 |     43.3 | 6.0e-5 abs      |
| `float16_expadd_split_bf16_denorm` |   2089 |        32 |     65.3 | 0               |
| `float16_shift_split_bf16`         |   1450 |        32 |     45.3 | 0               |
| `float16_bits_split_bf16`          |   1740 |        32 |     54.4 | 0               |
| `float16_direct_split_bf16`        |   2252 |        32 |     70.4 | 0               |
| `int8_scale_bf16`                  |    866 |        64 |     27.1 | 0               |
| `int8_scale_bf16_2term`            |    964 |        64 |     30.1 | 0               |
| `int8_scale_int_mul`               |    642 |        64 |     20.1 | 0               |
| `q6k_3term_prep`                   |   3434 |        32 |    107.3 | 0               |
| `q6k_3term_apply_x8`               |   1063 |        64 |     33.2 | 0               |
| `q6k_int_apply`                    |   2054 |        64 |     64.2 | 0               |

XDNA2 native vector width is 512 bits: 64 int8, 32 bf16/int16, 16 f32, 128
int4 lanes per register. The `_x8`/`_x16` probes exercise a quarter/half of a
native bf16 vector and are kept only for format-shaped cases. Probe choice:
[`README.md`](README.md) § Best choices.
