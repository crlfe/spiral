> Role: reference. Buffer-size ratios in the static flow and the target shapes
> behind them.

# Flow byte ratios

Formats and block sizes are from [`sizes.md`](sizes.md); shapes and formats are
from [`docs/targets.md`](../../../docs/targets.md). The fixed buffers are the
defaults in `flow.py`.

## Fixed buffers

| buffer  | bytes | composition                                     |
| :------ | ----: | :---------------------------------------------- |
| weights |  8192 | 256 rows x 16 cols bf16, one atomic tile        |
| inputs  |  4096 | 8 tokens x 256 rows bf16                        |
| outputs | 32768 | 128 output tiles, each 8 tokens x 16 cols bf16  |

The buffers carry byte counts, not shapes; the interpretation above uses the
256-row tile and 8 tokens. The configured ratio is **2:1:8**: one weight tile,
one input object, 128 output tiles. The output buffer is an accumulation of
128 tiles, not the output of one tile.

## Per tile

One 256x16 weight tile, 8 tokens, one 16-column output tile:

| weight format | W bytes | I bytes | O bytes | W:I:O    |
| :------------ | ------: | ------: | ------: | :------- |
| bf16          |    8192 |    4096 |     256 | 32:16:1  |
| q4_0          |    2304 |    4096 |     256 | 9:16:1   |
| q2_0          |    1152 |    4096 |     256 | 4.5:16:1 |

At one tile the flow is input-heavy. The 32 KiB output buffer is what makes
the configured ratio output-heavy: `32768 / 256 = 128` output tiles.

## Whole-matmul ratio

For `M = 8` tokens and a `K x N` matmul:

```text
I = 16 K bytes
O = 16 N bytes
W = K N b bytes
```

`b` is bytes per weight: `q2_0` 0.28125, `q4_0`/`q4_K` 0.5625, `q5_K` 0.6875,
`q6_K` 0.8203125, `q8_0` 1.0625, bf16 2.0. The ratio is
`W:I:O = W/I : 1 : O/I`, with `W/I = N b / 16` and `O/I = N/K`.

At `M = 1` the input and output bytes drop by 8x, so `W/I` rises by 8x while
`O/I` is unchanged. The 8-token input object is a prefill-like granularity; a
decode call would be far more weight-dominated.

| case                 |     K |      N |     W/I |    O/I |
| :------------------- | ----: | -----: | ------: | -----: |
| E2B FFN up           |  1536 |  12288 |   432.0 |   8.00 |
| E2B FFN down         | 12288 |   1536 |    54.0 |   0.12 |
| E2B attn k/v         |  1536 |    512 |    18.0 |   0.33 |
| E2B inp_gate         |  1536 |    256 |     9.0 |   0.17 |
| E2B tied head        |  1536 | 262144 | 13440.0 | 170.67 |
| 26B expert gate/up   |  2816 |   1408 |    49.5 |   0.50 |
| 26B expert down      |   704 |   2816 |    99.0 |   4.00 |
| 26B tied head        |  2816 | 262144 | 13440.0 |  93.09 |
| 31B FFN up           |  5376 |  21504 |   756.0 |   4.00 |
| 31B FFN down         | 21504 |   5376 |   189.0 |   0.25 |
| Qwen3.6 gate/up      |  2048 |    512 |    18.0 |   0.25 |
| Qwen3.6 down         |   512 |   2048 |    88.0 |   4.00 |
| ISTA gate/up         |  2560 |    640 |    11.2 |   0.25 |
| ISTA down            |   640 |   2560 |    45.0 |   4.00 |

## Loop counts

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

With the default 8192 weights, 4096 inputs and 32768 output buffer:

```text
W/I = 2 * col_tiles
O/I = 8 / row_bands
```

`col_tiles` must divide the output element count. With the default 32768 B
output buffer that is 16384 bf16 elements, so the valid counts are powers of
two. The table shows the nearest valid count.

| row_bands |   O/I | representative case |
| --------: | ----: | :------------------ |
|         1 |  8.00 | E2B FFN up          |
|         2 |  4.00 | 31B FFN up          |
|         8 |  1.00 | square              |
|        16 |  0.50 | 26B gate/up         |
|        32 |  0.25 | Qwen3.6 gate/up     |
|        64 | 0.125 | E2B FFN down        |

| col_tiles |   W/I | representative case |
| --------: | ----: | :------------------ |
|         1 |   2.0 | one tile            |
|         4 |   8.0 | E2B inp_gate        |
|         8 |  16.0 | attention k/v       |
|        64 | 128.0 | 26B expert down     |
|       128 | 256.0 | E2B FFN up, below   |
|       256 | 512.0 | E2B FFN up, above   |

## Per-group config

The first input object of each rep is the group config. It is input-sized, with
a 16-word `int32` header:

| word | field          |
| ---: | :------------- |
|    0 | magic          |
|    1 | `row_bands`    |
|    2 | `col_bands`    |
|    3 | `col_tiles`    |
|    4 | mode           |
|    5 | chain id       |
|    6 | chain position |
|    7 | rows offset    |
|    8 | rows length    |
|    9 | cols offset    |
|   10 | cols length    |
|   11 | output offset  |

Mode bits: `REDUCE_FROM_LEFT` (0), `REDUCE_TO_RIGHT` (1), `WRITE` (2).

`flow_begin` copies the header into a 64-byte per-tile config buffer. The
worker loads `row_bands`, `col_bands` and `col_tiles` from that buffer at
runtime; the host sequence stays static and uses the same compile-time values
for its fills. The first test keeps the header values fixed; later the host
values can change per call without rebuilding the sequence.

The config object is input-sized, so the header costs 64 B of the object and
the rest is data or padding. The four compute tiles in a group receive the same
object.

## L1 budget

The compute tile has 64 KiB. The three buffers and their depths must fit:

```text
L1 = weight_l1_depth * weight_bytes
   + input_l1_depth  * input_bytes
   + output_l1_depth * output_bytes
```

The current defaults use:

```text
2 * 8192 + 2 * 4096 + 1 * 32768 = 57344 B (56 KiB)
```

That leaves 8 KiB for the stack. A 2/2/1 split with 8 KiB weights, 8 KiB
inputs and 16 KiB outputs uses:

```text
2 * 8192 + 2 * 8192 + 1 * 16384 = 49152 B (48 KiB)
```

leaving 16 KiB.

## Tokens vs cols_per_band

The input and output objects fix two products:

```text
input_elems  = tokens * rows_per_band
output_elems = tokens * cols_per_band
```

With fixed buffers, tokens and `cols_per_band` are reciprocal. More tokens
means a narrower output band and therefore more `col_bands` at a fixed `N`.

At 16 KiB output and `N=262144` with `L=1`:

| tokens | cols_per_band | col_bands |
| -----: | ------------: | --------: |
|      1 |          8192 |         1 |
|     16 |           512 |        16 |
|     64 |           128 |        64 |

`col_bands` re-reads the input for every output band. The weights are streamed
once per band; the input traffic is `col_bands` times its object size.

## Tradeoffs

Every choice spends one of the same three budgets: the 64 KiB L1, the fixed
object size, or the input traffic.

- `weight_bytes`: `q4_0` is 2304 B per 256x16 tile, bf16 is 8192 B. The larger
  form takes L1 from inputs, outputs and depths.
- `input_bytes`: the object covers `tokens * rows_per_band`. More rows or more
  tokens means a larger object or fewer tokens.
- `output_bytes`: the object covers `tokens * cols_per_band`. More tokens or
  more columns means a larger object or more `col_bands`.
- depths: each extra copy is one object size. The 8/8/16 KiB example is 48 KiB;
  the current 8/4/32 KiB defaults are 56 KiB. The remaining KiB is the stack.
- `col_bands`: no L1 cost, but input traffic is multiplied by it.
- the reduce-right mask: `L` groups multiply the tokens supported by the fixed
  input buffer by `L`, but also multiply `col_bands` by `L` and require the
  input row split.

## Outliers

- **Output-heavy** (`O/I` well above 1): the tied output heads at 93-171, the
  E2B FFN up at 8, and the 31B FFN up or expert down at 4. These are the
  cases where the output band and the weight stream, not the input, dominate.
- **Input-heavy** (`O/I` well below 1): the E2B FFN down at 0.125, attention
  `k`/`v` at 0.33, `inp_gate` at 0.17, and the MoE gate/up at 0.25-0.5. Here
  the reduction rows outnumber the output columns.
- **Weight-heavy** (`W/I`): the heads at 13,440, the 31B FFN up at 756, and
  the 26B expert down at 99. The lightest is the ISTA gate/up at 11.2 because
  `Q2_0` weights are half the size of `Q4_0`.

The spread is large: `O/I` runs from 0.125 to 170.67, and `W/I` from 9 to
13,440 across these cases. A single fixed ratio cannot represent all of them.

## Implications for the flow

- The 2:1:8 configuration matches the E2B FFN up `O/I = 8` and a 128-output-tile
  accumulation. It is an up-projection/output-band case, not a universal
  matmul shape.
- Per tile, the same flow is input-heavy: 9:16:1 at `q4_0` and 32:16:1 at
  bf16. Which regime applies depends on whether one counts one weight tile or
  the full output band.
- Add an input-heavy case such as a `K`-large, `N`-small down projection
  (E2B FFN down is `I:O = 8:1`) to cover the opposite extreme.
- Decode and prefill are different corners. At 1 token with a 16 KiB output,
  the head fits one col band at `L=1`; at 16 tokens it needs 16 col bands and
  re-reads the input 16 times.
- The 48 KiB example leaves 16 KiB of L1, but the 16 KiB output object still
  caps `tokens * cols_per_band`. Every extra token or column is paid for in
  `col_bands`, not in more L1.
- The table's `W/I` counts the whole `K x N` matrix; the flow's 2:1 counts one
  256x16 tile, which is why its weight share is far lower.
- The weight share is format-sensitive. `Q2_0` halves it relative to
  `Q4_0`; `Q8_0` nearly doubles it.
