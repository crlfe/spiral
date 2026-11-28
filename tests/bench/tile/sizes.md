> Role: reference. llama.cpp `b12484-11-gd26efdb`.
> Source: `ggml/src/ggml-common.h` and `ggml/src/ggml.c`
> (`ggml_type_traits`).

# llama.cpp quantization block sizes

## Terminology

| term     | ggml aliases | meaning                   |
| :------- | :----------- | :------------------------ |
| `rows`   | `ne[0]`, `K` | input features, reduction |
| `cols`   | `ne[1]`, `N` | output features           |
| `tokens` | `M`          | activation rows / batch   |

The storage sections below quote ggml names (`ne[0]`, `QK`). From
`Dimension constraints` onward the document uses `rows` and `cols`.

Every quantized GGML tensor is stored as a sequence of blocks along `ne[0]`,
the innermost tensor dimension. For a weight tensor, the inner dimension is
`rows`, the reduction dimension. The block dimension is `QK`; the block byte
size is `sizeof(block_*)`.

Block sizes are the exact sizes asserted in `ggml-common.h`, not estimates from
the format names.

| type      | enum | `QK` | block bytes | bits/weight | notes               |
| :-------- | ---: | ---: | ----------: | ----------: | :------------------ |
| `mxfp4`   |   39 |   32 |          17 |        4.25 | E8M0 scale          |
| `q1_0`    |   41 |  128 |          18 |       1.125 | 1-bit block         |
| `q2_0`    |   42 |   64 |          18 |        2.25 | 2-bit block         |
| `q4_0`    |    2 |   32 |          18 |         4.5 | canonical Q4_0      |
| `iq4_nl`  |   20 |   32 |          18 |         4.5 | non-linear codebook |
| `q4_1`    |    3 |   32 |          20 |         5.0 | scale + min         |
| `q5_0`    |    6 |   32 |          22 |         5.5 |                     |
| `q5_1`    |    7 |   32 |          24 |         6.0 | scale + min         |
| `q8_0`    |    8 |   32 |          34 |         8.5 |                     |
| `nvfp4`   |   40 |   64 |          36 |         4.5 | 4 sub-block scales  |
| `iq1_s`   |   19 |  256 |          50 |      1.5625 | super-block         |
| `tq1_0`   |   34 |  256 |          54 |      1.6875 | ternary             |
| `iq1_m`   |   29 |  256 |          56 |        1.75 | super-block         |
| `iq2_xxs` |   16 |  256 |          66 |      2.0625 | super-block         |
| `tq2_0`   |   35 |  256 |          66 |      2.0625 | ternary             |
| `iq2_xs`  |   17 |  256 |          74 |      2.3125 | super-block         |
| `iq2_s`   |   22 |  256 |          82 |      2.5625 | super-block         |
| `q2_K`    |   10 |  256 |          84 |       2.625 | super-block         |
| `iq3_xxs` |   18 |  256 |          98 |      3.0625 | super-block         |
| `q3_K`    |   11 |  256 |         110 |      3.4375 | super-block         |
| `iq3_s`   |   21 |  256 |         110 |      3.4375 | super-block         |
| `iq4_xs`  |   23 |  256 |         136 |        4.25 | super-block         |
| `q4_K`    |   12 |  256 |         144 |         4.5 | super-block         |
| `q5_K`    |   13 |  256 |         176 |         5.5 | super-block         |
| `q6_K`    |   14 |  256 |         210 |      6.5625 | super-block         |

`q8_1` and `q8_K` are intermediate quantization formats and are not weight
storage formats, so they are omitted.

## Dimension constraints

For a quantized tensor:

```text
ne[0] % QK == 0
```

`ne[0]` is the quantized row length: `rows` for a weight matrix, and the same
`rows` for an activation row. The other dimensions (`ne[1]`, `ne[2]`, …) are
not constrained by the quantization block size directly, only by the row stride
and the operation's shape rules.

Consequences:

- A tensor with `rows = 1536` is valid for all 32-, 64-, 128- and 256-sized
  blocks because `1536 = 6 * 256`.
- A tensor with `rows = 32` is valid for `q4_0`/`q8_0` but **not** for any
  `QK_K = 256` type.
- Any `rows` that is a multiple of 256 is valid for every quantized type listed
  here.
- `ggml_row_size(type, ne0)` asserts `ne0 % QK == 0`; `ggml_quantize_chunk`
  also requires the starting offset to be block-aligned.

## Whole-matmul extents in the targets

These are full matmul weight dimensions, not tile sizes. The set follows
[`docs/targets.md`](../../../docs/targets.md) and excludes pure lookup tables,
`layer_output_scale` (`ne0 = 1`) and other non-matmul tensors. The tied
`token_embd` is included as an output-head matmul, not as a lookup.

| dimension     | smallest | largest |
| :------------ | -------: | ------: |
| weight `rows` |      320 |   21504 |
| weight `cols` |      256 |  262144 |

The extrema are:

- smallest `rows`: ISTA Qwen3.8 `hc_*_up` (320)
- largest `rows`: Gemma 4 31B FFN down (21504)
- smallest `cols`: Gemma 4 E2B `attn_k`, `attn_v`, `inp_gate` (256)
- largest `cols`: Gemma 4 tied `token_embd` output head (262144)

Caveats:

- Excluding the gated-residual `hc_*_up` path, the smallest `rows` is 512.
- Excluding the tied output head, the largest `cols` is 21504.
- The current backend pads `cols = 256` matmuls to 512 cols.

| set           |  gcd | largest power-of-two divisor |
| :------------ | ---: | ---------------------------: |
| weight `rows` |   64 |                           64 |
| weight `cols` |   64 |                           64 |

The 64 limit comes from dimensions such as 320, 704 and 2112: they are
multiples of 64, but not of 128. Values such as 640 and 1408 are multiples of
128 and do not lower the gcd. The `cols` gcd of 64 is what lets full right
reduction reach 64-col granularity; the `rows` gcd of 64 does not replace the
256-row tile requirement.

## Compute-tile layout: 256x16 with right-reduction mask

The atomic weight tile is **256 rows x 16 cols**, and this section assumes whole
256-row tiles. The array is **8 groups of 4 indexes**. A group is one hardware
column: four compute tiles, a memory tile and a shim tile. The four compute
tiles share the group's memory tile for output.

Each index owns a `cols/4` slice of the output, and at a fixed index the eight
groups form a left-to-right chain. A 7-bit mask, shared by all four indexes,
selects where each chain stops and writes. The memory tile is statically
configured to drain all four compute tiles in its group, so a group must have
either four writers or none. Sharing one mask across the four indexes
guarantees this: chain ends fall on the same groups for every index.

| property         | `cols/32` | full right, all set     |
| :--------------- | :-------- | :---------------------- |
| mask             | all clear | all set                 |
| chains per index | 8         | 1                       |
| rows per group   | `rows`    | `rows/8`                |
| cols per chain   | `cols/32` | `cols/4`                |
| cols granularity | 512       | 64                      |
| reduction        | none      | 8-way right             |
| legality         | always    | `rows` multiple of 2048 |

`cols` granularity is the smallest `cols` that fills whole 16-col compute tiles
without padding.

### `cols/32`

Every compute tile owns `cols/32` cols and all rows, and writes its own output.
There is no reduction and no weight duplication. This is exact when `cols` is a
multiple of 512; otherwise the last wave leaves cores idle or processes padded
cols.

```text
cols utilization = cols / (512 * ceil(cols / 512))
```

### Full right reduction

Each index owns `cols/4` output cols. Its eight groups own `rows/8` rows each
and pass partial sums right; only the rightmost group of a chain writes. The
four indexes own disjoint cols slices, so the mask alone decides where a chain
ends.

- No weight duplication: indexes split `cols` and groups split `rows`, so each
  weight is read once.
- Tokens are not split, so single-token decode still uses all 32 tiles.
- Full right reduction needs `cols` to be a multiple of 64.
- `rows/8` must be a whole number of 256-row tiles, so this endpoint requires
  `rows` to be a multiple of 2048. Use a shorter chain length otherwise.

### The mask between them

Let bit `g` mean "group `g` passes its partial sum right into group `g+1`".
Then the number of chains per index is:

```text
chains = 8 - popcount(mask)
```

- All bits clear: eight independent chains of length 1 = `cols/32`.
- All bits set: one chain of length 8 = full right reduction.
- Intermediate masks create shorter chains; alternating bits give four chains
  of length 2.

Each chain gets its own `cols` slice and splits `rows` across its groups. The
host must adjust fills and drains to match: each compute needs its chain id,
position, `rows` offset/length, `cols` offset/length and whether it reduces or
writes.

With `L` groups per chain and `C = 8/L` chains per index:

```text
cols per chain = cols / (4*C) = cols*L / 32
```

so whole 16-col tiles require:

```text
L = 1 -> cols multiple 512
L = 2 -> cols multiple 256
L = 4 -> cols multiple 128
L = 8 -> cols multiple 64
```

`rows/L` must be a whole number of 256-row tiles:

```text
(rows / L) % 256 == 0
```

For example, `rows=2112`, `cols=2816` cannot use a 256x16 tile at all because
`rows` is not a multiple of 256. With a 64-row tile it would use `L=2`.

### 256x16 target coverage

`L` is the largest equal chain length that keeps whole 256-row tiles and 16-col
tiles. Cases with `rows` not divisible by 256 are outside this tile.

| target pair               |       rows |      cols |        L | result   |
| :------------------------ | ---------: | --------: | -------: | :------- |
| Gemma 4 E2B Q4_0          |       1536 | mult. 256 |        2 | works    |
| Gemma 4 E2B Q4_0          | mult. 2048 |  mult. 64 |        8 | works    |
| Gemma 4 E2B Q6_K head     |       1536 |    262144 |        2 | works    |
| Gemma 26B Q6_K head       |       2816 |    262144 |        1 | works    |
| Gemma 31B Q4_0 token head |       5376 |    262144 | 1 or 7+1 | works    |
| Gemma 26B                 |       2816 |      1408 |        1 | pad 1536 |
| Gemma 26B                 |       2816 |      2112 |        1 | pad 2560 |
| Gemma 26B                 |       2112 |      2816 |        - | 64-row   |
| Gemma 26B                 |        704 |      2816 |        - | 64-row   |
| ISTA Q2_0                 |       2560 |       640 |        2 | pad 768  |
| ISTA Q2_0                 |        640 |      2560 |        - | 64-row   |
| ISTA Q2_0                 |        320 | mult. 512 |        - | 64-row   |
| Qwen3.6                   |       2048 |       512 |        8 | works    |
| Qwen3.6                   |        512 |      2048 |        2 | works    |
| Qwen3.8                   |       5120 |     17408 |        4 | works    |
| Qwen3.8                   |      17408 |      5120 |        4 | works    |
| Gemma 31B                 |       5376 |     21504 | 1 or 7+1 | works    |
| Gemma 31B                 |      21504 |      5376 |        4 | works    |

Gemma 4 E2B `rows` are 2048, 4096, 6144 and 12288; all have `L = 8`.

The current targets need `L = 1, 2, 4, 8` plus one uneven `7+1` split for
`rows = 5376`. The `rows` values 320, 640, 704 and 2112 need the separate
64-row tile path.

Avoid layouts that split tokens across cores unless the decoded weights are
shared, because they duplicate weight traffic and dequantization.

## Fusion

llama.cpp may fuse column-parallel matmuls that share `rows` into one wider
`cols`, for example FFN gate+up, and potentially Q/K/V. That changes `cols` and
therefore which chain length is legal, but it does not change `rows` or the
256-row tile requirement.

Do not assume those fusions are available:

- Q/K/V fusion can be blocked by the QK-norm/RoPE gaps.
- `inp_gate`/`proj` is sequential, not a column concat.
- The current backend pads `cols = 256` to 512 rather than fusing it.

## Removed packed layouts

Current llama.cpp does **not** store `Q4_0_4_4`, `Q4_0_4_8`, `Q4_0_8_8`,
`IQ4_NL_4_4`, `IQ4_NL_4_8` or `IQ4_NL_8_8` as separate GGUF types. Those enum
values are marked removed; repacking is done at runtime. Any tile experiment
should therefore treat the canonical block layouts above as the storage
formats and keep backend-specific packing out of the on-disk format.

## Implication for tile experiments

For the 256x16 atomic tile, `rows` must be a multiple of 256. The target `rows`
values 320, 640, 704 and 2112 fall outside that and need the 64-row path.

The byte sizes above determine the packed bytes for a weight tile with `rows`
rows and `cols` cols before any Spiral-specific repacking. Each of the `cols` is
stored as `rows/QK` blocks:

```text
packed_bytes = cols * (rows / QK) * block_bytes
```
