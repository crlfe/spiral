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

## bf16 mmul shapes (`mmul_support.py`)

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

### Real Q4_0 kernel, four tokens

The stream now uses four tokens, the mmul's M width, so `flow_stream.cc` makes
one `unpack_mmul<256, 16>` call per assembled tile. Because the 4096-element
band is unchanged, halving tokens doubles the columns each compute covers
(`band_elems / tokens`), so a group spans 4096 columns instead of 2048 and
fewer groups are active. `--row-tiles 2` is separate: it puts two 256-row bands
in one 4 KiB input object, the same input buffer and L1 as the earlier 8-token
probe, and does not change the column span. The config carries `full_groups`
and `row_tail`, so a shape whose row bands are not a multiple of `row_tiles`
runs whole groups plus a tail loop: the weight stream keeps the exact
`ceil(rows / 256)` row bands and only the tail input object is padded. That
keeps 704 x 2816 at 768 rows instead of 1024. Measured 2026-11-30, `--reps 8`,
warmup 5, 20 iterations; Tctl 42.9 to 85.5 C, fans reached 2619 RPM. Time is
the device average divided by `reps`.

| shape (rows x cols) | active groups | us/pass | cycles/tile | weights/cycle |
| :------------------ | ------------: | ------: | ----------: | ------------: |
| 512 x 2048          |             1 |    94.4 |        2656 |          6.17 |
| 704 x 2816          |             1 |   173.1 |        2360 |          6.94 |
| 1536 x 12288        |             3 |   469.5 |        2201 |         22.34 |
| 12288 x 1536        |             1 |  1382.2 |        2160 |          7.59 |

`cycles/tile` is one 256x16 tile against one row tile of four tokens;
`weights/cycle` counts all active compute tiles (4 per active group), so per
compute it is 1.54, 1.74, 1.86 and 1.90. Against the production 2.078 that is
much closer than the 0.6-1.0 of the 8-token double-unpack version. The single
call roughly halves the small shapes: 512 x 2048 171.4 to 94.4 us, and
12288 x 1536 2540.6 to 1382.2 us. 1536 x 12288 is flat (458.0 to 469.5 us)
because the wider group span cuts it from six active groups to three, trading
the second unpack for half the compute tiles. 704 x 2816 is 173.1 us and moves
1.23 MB for 1.12 MB of weights (1.10x); the tail loop removed the earlier
768-to-1024 row padding. 12288 x 1536 still has one active group, so it remains
compute-starved. The 512 x 2048 and 704 x 2816 runs are below a quarter of the
peak, where the per-call floor dominates.

The stream kernel adds 768 B of `.text`; the `unpack_mmul` body is 3200 B. The
tail loop and config grow the whole compute-tile program to 6432 B (39.3% of
the 16 KiB program memory). The stack frame is 2752 B.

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
