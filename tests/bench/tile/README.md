> Role: orientation. What the tile dataflow probe builds and how to run it.

# Tile dataflow (256x16)

`flow.py` builds an 8-group x 4-index dataflow for the 256x16 atomic tile and
runs it with a toy kernel. Each compute tile adds one unit per atomic tile into
a float32 accumulator, so a reduction chain can be checked end to end. It is a
transport and scheduling probe: the tiled kernel does no dequant or mmul, so
its numbers are dataflow ceilings, not matmul times. `--weight-stream` keeps
the same dataflow but runs the real Q4_0 dequant and mmul from `src/quants`
against the streamed 256x16 tiles.

Target dimensions and quantization blocks are in [`sizes.md`](sizes.md).
Measured bandwidth is in [`../MEASUREMENTS.md`](../MEASUREMENTS.md).

## Files

| file             | role                                            |
| :--------------- | :---------------------------------------------- |
| `flow.py`        | driver, dataflow, shape planner, verification   |
| `flow_begin.cc`  | copy the config header into the per-tile buffer |
| `flow_zero.cc`   | clear the float32 accumulator                   |
| `flow_accum.cc`  | toy accumulate step                             |
| `flow_stream.cc` | stream block drain, carry, real Q4_0 mmul       |
| `flow_reduce.cc` | float32 cascade pass                            |
| `flow_write.cc`  | round the band and store bf16                   |
| `tile_sizes.py`  | target-model 256x16/64x16/64x32 comparison      |
| `sizes.md`       | artifact and format reference                   |

Each external function lives in its own `.cc`: aiecc compiles the whole source
once per function, so two in one file collide at link time.

## Layout

Eight groups, one per hardware column. Each group is a shim tile (row 0), a
MemTile (row 1) and four compute tiles (rows 2-5). The four compute tiles are
the group's *indexes*; each owns a distinct slice of the output columns. At a
fixed index the eight groups form a left-to-right chain, and a compute tile
declares an east cascade edge to the same index in the next group. The
rightmost group has no right neighbor.

## Buffers

| buffer      | bytes | composition                                     |
| :---------- | ----: | :---------------------------------------------- |
| weights     |  8192 | 256 rows x 16 cols bf16, one atomic weight tile |
| inputs      |  4096 | 8 tokens x 256 rows bf16                        |
| accumulator | 16384 | 4096 output elements, float32                   |
| outputs     |  8192 | 4096 output elements bf16, 32 8x16 output tiles |
| config      |    32 | 8 int32 words                                   |

One compute tile owns one accumulator and one output band of 4096 elements. At
8 tokens that band is 512 cols, so the fixed ratio is **2:1:2** (weights 8192,
inputs 4096, output 8192). The output object is written once per band; it is
not an accumulation buffer. These are the tiled defaults; `--weight-stream`
defaults to an 8192 B accumulator and a 4096 B output band (2048 elements), so
four tokens still cover 512 columns per compute.

At the atomic tile the picture is different: one 256x16 weight tile against one
8-token input object and one 8-token output tile is 32:16:1 at bf16 and 9:16:1
at `q4_0`, so one tile is input-heavy. The band is what makes the configured
ratio output-heavy.

The compute tile has 64 KiB of L1. The four data buffers and their depths must
fit:

```text
L1 = weight_l1_depth * weight_bytes
   + input_l1_depth  * input_bytes
   + output_l1_depth * output_bytes
   + accum_bytes
```

The defaults use L1 depths 2/2/2, which is:

```text
2 * 8192 + 2 * 4096 + 2 * 8192 + 16384 = 57344 B (56 KiB)
```

plus the 32 B config buffer, leaving 8 KiB for the stack. The accumulator is a
single buffer: unlike the FIFOs it is never double-buffered, because it is
scratch, not a transport.

Depth options: `--weight-l1-depth`, `--weight-l2-depth`, `--input-l1-depth`,
`--input-l2-depth`, `--output-l1-depth`, `--output-l2-depth`.

Size options: `--weight-bytes` (8192), `--input-bytes` (4096) and
`--accum-bytes` (16384 tiled, 8192 with `--weight-stream`). The accumulator
holds `accum_bytes / 4` float32 elements, and the output band is the same
element count in bf16 (`accum_bytes / 2` bytes).

## Dataflow

- **Weights.** One read shim channel per group. The group's MemTile splits the
  stream across its four indexes.
- **Inputs.** One read shim channel per group, forwarded to the group's
  MemTile, whose four consumers each receive the same object. The fan-out
  cannot live on a shim tile: `aie.objectfifo.link` is rejected there.
- **Config.** One input-sized object per group, sent at the start of each rep.
  `flow_begin` copies its header into a per-tile buffer.
- **Outputs.** The group's four output streams join at its MemTile and drain to
  main memory. Only chain ends drain; a group that only forwards never acquires
  the output object.

## Accumulator and cascade

Each band runs four kernels:

| kernel        | called            | work                                    |
| :------------ | :---------------- | :-------------------------------------- |
| `flow_zero`   | once per band     | clear the float32 accumulator           |
| `flow_accum`  | per row band/tile | add this atomic tile's result           |
| `flow_reduce` | once per band     | read west, then forward east or nothing |
| `flow_write`  | once per band     | round the band to bf16, store           |

Deferring the rounding is the point of the accumulator: every row band adds in
float32, the chain cascades float32 (16 lanes per `get_scd_v16float`/`put_mcd`
transfer), and only `flow_write` rounds once per band. In the toy kernel each
atomic tile adds one unit per row band, so a chain of `L` groups writes
`L * row_bands`; the run checks every chain end and every non-writer's untouched
region.

## Right-reduction mask

`--reduce-mask` is a 7-bit mask shared by the four indexes. Bit `g` means group
`g` passes its partial sum east into group `g+1`; a group whose bit is clear
ends the chain and writes. The eight groups form `8 - popcount(mask)` chains,
and the host drains exactly the chain ends. Sharing one mask across the
indexes keeps every chain ending on the same groups, which is the MemTile's
all-four-or-none drain requirement.

The mode word per group follows from the mask:

| group position | mode                                  |
| :------------- | :------------------------------------ |
| chain start    | `WRITE`                               |
| chain middle   | `REDUCE_FROM_LEFT \| REDUCE_TO_RIGHT` |
| chain end      | `REDUCE_FROM_LEFT \| WRITE`           |
| chain of one   | `WRITE`                               |

The kernel reads the mode at runtime. The mask itself is compile-time because
it decides the host drain set. The four uniform masks are `0x00` (L=1, no
reduction), `0x55` (L=2), `0x77` (L=4) and `0x7F` (L=8).

## Per-group config

The first input object of each rep is the group config, a 4-word `int32`
header:

| word | field       |
| ---: | :---------- |
|    0 | `row_bands` |
|    1 | `col_bands` |
|    2 | `col_tiles` |
|    3 | mode        |

The worker loads all four at runtime. The host sequence uses the same
compile-time values for its fills. The config object is input-sized, so the
header costs 16 B and the rest is padding. The reduce mask is not in the
header; it is compile-time only.

## Loop counts and shape planner

`--row-bands` is the number of input acquires per output, and therefore the
accumulation depth. `--col-bands` is the number of output acquires per output;
the inputs are re-read for each one. `--col-tiles` is the number of atomic
16-column tiles inside one output band.

```text
W/I = col_tiles * weight_bytes / input_bytes
O/I = output_bytes / (row_bands * input_bytes)
```

`col_bands` cancels out of both ratios. It repeats the input and output
traffic, so it is a cost, not a ratio control.

With the defaults (`W/I = 2 * col_tiles`, `O/I = 2 / row_bands`):

| row_bands |   O/I |
| --------: | ----: |
|         1 |  2.00 |
|         2 |  1.00 |
|         8 |  0.25 |
|        16 | 0.125 |
|        32 | 0.063 |
|        64 | 0.031 |

| col_tiles |   W/I |
| --------: | ----: |
|         1 |   2.0 |
|         4 |   8.0 |
|         8 |  16.0 |
|        16 |  32.0 |
|        32 |  64.0 |

`col_tiles` must divide the band element count, so with 4096 elements the valid
counts are powers of two and 32 is the full band at 8 tokens. The target
dimensions are in [`sizes.md`](sizes.md).

For a whole `rows x cols` matmul at 8 tokens, `W/I = cols * b / 16` and
`O/I = cols / rows`, where `b` is bytes per weight (`q4_0` 0.5625, `q6_k`
0.8203125, bf16 2.0). The spread is large:

| case            |   rows |   cols |     W/I |    O/I |
| :-------------- | -----: | -----: | ------: | -----: |
| E2B FFN up      |   1536 |  12288 |   432.0 |   8.00 |
| E2B FFN down    |  12288 |   1536 |    54.0 |   0.12 |
| 26B expert down |    704 |   2816 |    99.0 |   4.00 |
| E2B tied head   |   1536 | 262144 | 13440.0 | 170.67 |

The flow's fixed buffers count one 8 KiB weight tile against one 4 KiB input
object, so its per-band `W/I` is far lower than the whole-matrix figure.

`--rows`/`--cols` take a full matmul shape and derive the band counts. With
equal chains of length `L`, each group owns `rows/L` rows and the array covers
`16384/L` cols per band:

```text
row_bands = ceil(rows / (256 L))
col_bands = ceil(cols / (16384 / L))
col_tiles = band_elems / (tokens * 16)
```

The band and output object are fixed across shapes, so only `L` is free. For
the tiled path, when `--reduce-mask` is omitted, the planner tries
`L = 1, 2, 4, 8` and picks the one with the smallest padded weight matrix,
breaking ties toward the shorter chain. Padded rows are a multiple of
`256 L`, padded cols a multiple of `16384 / L`; a shape that misses either
quantum pays for it in weight traffic. The stream planner uses the same band
geometry but estimates pass time instead; see the stream section. The run
prints the padded shape it covers, and `--reduce-mask` overrides the plan.

Column padding therefore comes from the `16384/L` quantum, and row padding
from `256 L`. The planner trades one against the other.

## Bandwidth estimate

The run reports the bytes moved per call and two rates:

- **total bandwidth**: all moved bytes, padded traffic included.
- **weight bandwidth**: only the unpadded `rows * cols` matrix bytes.

The difference is the padding. Weights are the stream a real matmul spends its
time on; inputs and outputs are small in the shapes in `sizes.md`. The total
rate includes the fixed per-call cost, so small shapes read a little lower than
large ones.

## Tradeoffs

- **Weight format.** `q4_0` is 2304 B per 256x16 tile and bf16 is 8192 B. A
  larger object takes L1 from inputs, outputs and depths.
- **Input and output size.** `input_bytes` fixes `row_tiles * tokens *
  rows_per_band`; `output_bytes` fixes `tokens * cols_per_band`. More tokens
  means a narrower band and more `col_bands` at a fixed cols.
- **Depths.** Each extra copy is one object size.
- **`col_bands`.** No L1 cost, but it repeats the input traffic.
- **Mask length `L`.** It splits rows across groups and shrinks the column
  quantum, but it pads rows to a multiple of `256 L`.

## Streamed weights (`--weight-stream`)

The stream path keeps the same inputs, accumulator, cascade and output objects
but replaces the 8192 B bf16 weight object with a byte stream:

- The host packs `[group][col band][row band][block][compute][block]`, one
  2048 B block per (row band, block, compute). A 2304 B Q4_0 tile sits at
  `col_tile * 2304` inside the compute's row-band stream. When the group's tile
  count is a multiple of 8 the stream is a whole number of blocks; otherwise
  the last block is partly padded, and that padding is only at the end of the
  group's columns.
- The compute tile takes a tile in place when it fits in the block and
  assembles a straddling tile in the 2304 B carry. Two state words
  (`carry_len`, `tile`) carry across blocks and reset when the row band's first
  block arrives.
- The config header has eight words: the six above plus `full_groups` and
  `row_tail`. The counts are runtime data, so one program serves every shape.
  `col_tiles` is per group: a group whose column group is past the matrix gets
  `col_tiles = 0` and no weight fill.
- Weights run the real `spiral::quants::q4_0::unpack_mmul<256, 16>` from
  `src/quants`. Four tokens is one mmul group, so each stream tile makes one
  call. `flow_stream` adds 768 B of `.text` (the `unpack_mmul` body is 3200 B)
  and a 2752 B stack frame; the whole compute-tile program is 6368-6432 B
  (38.9-39.3% of the 16 KiB program memory).
- The stream defaults to a 2048-element band: an 8 KiB accumulator and a 4 KiB
  output band, so a group spans `COMPUTES_PER_GROUP * band_elems / tokens =
  2048` columns. A uniform chain of `L` groups splits the rows: group `g` has
  chain position `g % L` and column group `g // L`, each group streams its row
  chunk for that column group, and the f32 cascade sums the chain. The planner
  estimates a pass as the larger of the per-compute tile work and the weight
  stream, then picks the chain that minimises it, with padded rows and then the
  longer chain as tie-breaks. `--reduce-mask` overrides the choice; `0` is the
  least-padding, lowest-parallelism option. Because the objective is time, the
  planner may accept row padding for more active groups: 704 x 2816 picks
  `L = 4` and pads 704 rows to 1024, while `--reduce-mask 0` keeps 768.
- The planner may use more than one column band. Each band carries only its
  live 64-column tiles, so a partial last band has no column padding. This
  admits the 21504-column FFN and the 262144-column head (16 bands at the
  default band, 8 with a 16 KiB band) as well as the four shapes above. The
  current planner picks `L = 2` on 512 x 2048, `L = 4` on 704 x 2816,
  `L = 8` on 12288 x 1536, `L = 2` on 1536 x 12288, `L = 2` on 5376 x 21504,
  and `L = 4` on 21504 x 5376.
- The aiecc build passes `--reclaim-runtime-bds`, so a stream with many column
  bands reuses the shim buffer descriptors instead of running out.
- A single submission is limited to nine column bands (216 awaited transfers);
  ten bands (240) TDR the NPU. A 16 KiB accumulator halves the band count, so
  the 262144 head fits in eight bands; wider matrices use separate
  `--cols`/`--col-start` chunks of at most nine bands. The 16 KiB band is for
  the head: on the 21504 shapes it removes padding but loses parallelism,
  falling to about 40 GB/s useful against 47 GB/s at 8 KiB.
- `--row-tiles` (default 2 for the stream, 1 for the tiled toy) sets how many
  256-row row bands one input acquire covers. At four tokens and two row tiles
  the object is `2 * 4 * 256 * 2 = 4096 B`, the same input buffer and L1 as the
  earlier 8-token/one-row-tile probe. The dataflow acquires the object once and
  calls the kernel once per row tile, passing the row-tile index. `row_tiles`
  changes only the row grouping; the column span is set by `band_elems` and
  `tokens`.
- The last group is a tail. `row_bands // row_tiles` full input acquires are
  followed by one guarded `range_(row_tail)` acquire, so `row_bands` need not
  be a multiple of `row_tiles`. The weight stream keeps the exact
  `ceil(rows / 256)` row bands; only the tail input object is padded with the
  unused row tiles.

The run checks the band against a NumPy Q4_0 reference built from the same
repack. The output is bf16, so the comparison uses a 1% relative tolerance;
the measured worst case is about 0.5% of the peak.

## 64x16 weights (`--tile-rows 64`)

The 64-row path packs one 64x16 record pair per weight tile: two 288 B records,
576 B total. It uses `row_tiles = 8` by default, so one 4 KiB input object
covers eight 64-row bands. The planner uses a `64 * L` row quantum and packs
the same per-band live tiles as the 256-row path. The stream kernel has a local
`flow_tile_64` that dequantizes one record pair; the production header and the
256-row transport are unchanged.

The padded row tail is not packed. `live_row_bands` maps `rows` to the number
of live row bands in each chain position, and each group's config carries its
own full/tail input-object counts. Input and weight taps move only the live
bands; a position entirely past the live rows gets no fill but still runs the
zero/reduce step and forwards a zero partial. The stream kernel is unchanged;
only the per-group config and the host taps differ. `--no-row-tail` restores
the old full-padding layout for A/B.

Formats with a 256-element superblock (`QK = 256`) cannot use 64-row tiles
because their block spans the whole tile height. The 32- and 64-element formats
(`q4_0`, `q8_0`, `iq4_nl`, `q2_0`) can.

Measured on 2026-12-03, same settings as the 256-row table, useful weight GB/s:

| shape      | 256x16 | 64x16 | notes                                         |
| :--------- | -----: | ----: | :-------------------------------------------- |
| 512x2048   |   10.2 |  15.7 | finer chain uses all groups                   |
| 704x2816   |   19.2 |  21.7 | `L=8`; `L=4` within run noise                 |
| 1536x12288 |   42.7 |  45.7 | row-exact, still faster                       |
| 12288x1536 |   48.5 |  49.7 | row-exact, near tie                           |
| 5376x21504 |   48.9 |  55.6 | row padding removed                           |
| 21504x5376 |   48.5 |  56.9 | row and column exact                          |
| 2816x1408  |   29.3 |  33.7 | row tail dropped; was 24.3 with full tail     |
| 2816x2112  |   30.7 |  39.6 | rows exact at both tile heights               |
| 2112x2816  |   25.3 |  36.7 | 2112 rows: 2304 at 256, exact at 64           |

The 64-row path now wins on every measured shape. Dropping the row tail moved
704x2816 from 13.63 MB to 9.37 MB per call and 2816x1408 from 22.02 MB to
20.19 MB, which turned the latter's earlier loss into a win. The 256x16
column predates live-row packing and is therefore conservative; on 704x2816
the 256-row path improves by about 8% with the tail dropped (451 vs 490 us),
and 2112x2816 is a tie. The 64-row dequant body is 3280 B of `.text` with a 4160 B
stack frame; the 256-row `unpack_mmul` body in the same build is 3200 B with a
2688 B stack frame, and the stream object grows by 12 B. The 26B head is
`Q6_K`, so it stays on the 256-row path. The earlier bf16 object-size model
overstated the benefit because it ignored the planner's chain and
block-rounding costs.

The 262144-column head is not measured here: at the default band it needs 64
column bands, over the host submission limit, so it stays on the 256-row path.
`64x32` is not implemented; the theoretical comparison says it has identical
padding to `64x16`, so it would only be a tile-count/object-size experiment.

## Tile-size comparison (`tile_sizes.py`)

`tile_sizes.py` parses the target matmuls in [`sizes.md`](sizes.md), restricts
64-row tiles to formats with a block of at most 64 rows, and compares padded
weight bytes, tile counts, and mean tile sizes for `256x16`, `64x16`, and
`64x32`. It models the live-row packing used by the probe, so a tile shape
rounds up to whole tiles of its own row height and drops the padded tail; the
planner's chain length is shown for context but no longer changes the packed
bytes. It is offline and needs no NPU.

The result is clear about the choice:

- On the 64-row-compatible targets, `64x16` and `64x32` have **identical
  padded weight bytes**, and both are **exact**: every target row extent is a
  multiple of 64 and every column extent a multiple of 64, so the aggregate is
  1.000x against 0.966 GB useful.
- `256x16` pads 1.09x on the 704-row and 2112-row 26B tensors (768 and 2304
  rows); its aggregate is still 1.001x because the 31B head dominates, which
  is why the aggregate alone hides the small-shape win.
- `64x32` has **2x fewer tiles** and **2x larger mean tile bytes** than
  `64x16`. That is a dataflow/kernel-overhead tradeoff, not a padding win.

So padding argues for a 64-row tile, but does not choose between `64x16` and
`64x32`. `64x16` is the smaller change to the existing 16-column transport and
single-tile kernel; `64x32` is the lower-tile-count option and matches the
faster fused compute probe. The script is the reference for the traffic side;
the compute/dataflow decision still needs the probe.

## Usage

```sh
source tools/env.sh

python tests/bench/tile/flow.py                 # smoke run with defaults
python tests/bench/tile/flow.py --compile       # build only
python tests/bench/tile/flow.py --mlir out.mlir # emit the design MLIR
python tests/bench/tile/flow.py --rows 1536 --cols 12288 --reps 4
python tests/bench/tile/flow.py --rows 704 --cols 2816 --reduce-mask 0x7F
python tests/bench/tile/flow.py --tile-rows 64 --rows 704 --cols 2816
python tests/bench/tile/flow.py --tile-rows 64 --rows 704 --cols 2816 --no-row-tail
python tests/bench/tile/tile_sizes.py   # offline tile-size comparison
```

`--tile-rows 64` uses 576 B weight tiles, an 8-row-tile input object, and 4 KiB
of input; the 256-row path keeps its 2304 B tiles and 4 KiB input object.
`--no-row-tail` packs the padded row tail, which is only useful for A/B.

`--warmup` and `--iters` control the timed calls, `--reps` the sequence repeats
per call. `--no-cache` bypasses the aiecc build cache. The 262144-column head
fits in one eight-band dispatch with `--accum-bytes 16384`; at the default band
it is two `--cols 131072` chunks at `--col-start` 0 and 131072. The default has
`--col-tiles 1`, so the smoke run treats the whole band as one toy tile;
`--rows`/`--cols` sets the real 16-col tiles: 32 for both paths, from eight
tokens over the 4096-element tiled band and four tokens over the 2048-element
stream band.

## Reconfiguration boundary and benchmark scope

Production avoids reprogramming the NPU or its ObjectFifos per shape; a
reconfiguration costs about 3 ms. The intended production host generates
ctrlcode at runtime and drives DMA sizes and strides from the shape. This
probe deliberately keeps the host static: it builds one design per shape with
exact buffers, so it can measure the kernel/dataflow without paying host
ctrlcode or reconfiguration costs. The table separates the two models.

| item                                          | production target                | this probe              |
| :-------------------------------------------- | :------------------------------- | :---------------------- |
| topology and ObjectFifo depths                | fixed                            | fixed                   |
| buffer capacities, band size                  | fixed per model                  | exact per shape         |
| reduce mask / chain `L`                       | runtime ctrlcode                 | `CompileTime` per shape |
| `row_tiles`                                   | fixed max 8                      | `CompileTime` per shape |
| `col_bands`, `stream_cols`, taps              | runtime ctrlcode                 | host build per shape    |
| `row_bands`, `full_groups`, `row_tail`, mode  | runtime config                   | runtime config          |
| `col_tiles`, `tile_bytes`, blocks             | runtime config                   | runtime config          |
| weights, inputs, outputs, `col_start`         | runtime data                     | runtime data            |

What the numbers mean: each row is NPU kernel/dataflow time for one static
design per shape. Host ctrlcode generation, the 3 ms reconfiguration, and any
fixed-max buffer pressure are excluded. Because the probe sizes buffers per
shape, its L1 footprint is a lower bound; production max-capacity buffers may
be larger. Treat the planner's per-shape `L` as an upper bound, not as a
production reconfiguration.

Why not make the probe dynamic: the Python JIT accepts runtime tap
sizes/strides and runtime conditional transfers with fixed-max buffers
(`tests/poc/invoke.py --emitc` and `--emitc-if`), but direct `DispatchTime`
values fail once they enter Python arithmetic, shapes, loops, or worker
configuration. A dynamic probe would be a separate static-body/max-buffer
design, not a small annotation change.

Production target: with a fixed 8 KiB band and a fixed maximum
`row_tiles = 8` (16 KiB input object), one design covers every measured shape.
The max object uses 55,592 B of L1 and measured equal or faster than exact
per-shape buffers, so `row_tiles` does not need to be dynamic. The
262144-column head is two 8-band chunks at 59.5 GB/s useful, better than the
16 KiB single dispatch at 58.7 GB/s and without a second band signature.
Runtime `L` also removes the four-mask schedule (`0x00`, `0x55`, `0x77`,
`0x7F`) that the static planner would otherwise require.

## Limits

The current flow implements the simple configuration:

- **Uniform `col_bands`.** Every group takes the same number of output bands;
  per-chain band counts are not implemented.
- **Idle groups only with the stream.** The tiled path runs all eight groups.
  `--weight-stream` sets past-the-end groups to `col_tiles = 0`, but a partial
  group still drains the zero tail of its 2048-element band.
- **Whole objects.** Fills and drains move whole objects; there is no chunked
  transport.
- **Fixed band.** The accumulator, output object and band are the same for
  every shape; only the chain length is planned. The stream band is 2048
  elements (32 col tiles at four tokens); the tiled path keeps 4096 (32 col
  tiles at eight tokens).
- **Full output band.** Weights pack only the live tiles in each column band,
  but the output accumulator and drain still cover the full band; a partial
  band writes and moves its zero tail.
- **Compile-time mask.** The mask decides which groups the host drains, so a new
  mask is a rebuild.
- **Tail input object.** The `row_tail` object is a full `row_tiles` wide, so
  the last partial group pads input traffic only, not weights.
