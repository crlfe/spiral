> Role: reference. llama.cpp quantization blocks and the target matmul
> dimensions. History: `git log -- tests/bench/tile/sizes.md`.

# Target matmul dimensions

The tile experiments serve a fixed set of GGUF artifacts. This file is the
reference for what those artifacts contain: the quantization block layout, the
matmul dimensions, and the granularity those dimensions impose. It describes
the artifacts, not a schedule; the dataflow that consumes them is in
[`README.md`](README.md).

## Terminology

| term     | ggml aliases | meaning                   |
| :------- | :----------- | :------------------------ |
| `rows`   | `ne[0]`, `K` | input features, reduction |
| `cols`   | `ne[1]`, `N` | output features           |
| `tokens` | `M`          | activation rows / batch   |

The storage sections below quote ggml names (`ne[0]`, `QK`). From `Target
matmuls` onward the document uses `rows` and `cols`.

## Quantization blocks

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
| `q5_1`    |    7 |   32 |          24 |         6.0 |                     |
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

## Target matmuls

Matmul weights only; token embeddings used as lookups, `layer_output_scale`
(`ne0 = 1`) and other non-matmul tensors are excluded. The tied `token_embd`
is included as an output head. Expert tensors repeat per expert and are listed
once. `rows`/`cols` are the full matrix, not a tile.

| artifact     | tensor                 |       rows |       cols | format |
| :----------- | :--------------------- | ---------: | ---------: | :----- |
| ISTA Qwen3.8 | `ffn_gate_exps`/up     |       2560 |        640 | `Q2_0` |
|              | `ffn_down_exps`        |        640 |       2560 | `Q2_0` |
|              | `hc_*_up`              |        320 |          — | `Q2_0` |
| Gemma 4 E2B  | `ffn_gate`/`ffn_up`    |       1536 | 6144/12288 | `Q4_0` |
|              | `ffn_down`             | 6144/12288 |       1536 | `Q4_0` |
|              | `attn_k`/`attn_v`      |       1536 |        512 | `Q4_0` |
|              | `inp_gate`             |       1536 |        256 | `Q4_0` |
|              | `token_embd` (head)    |       1536 |     262144 | `Q6_K` |
|              | `per_layer_model_proj` |       1536 |       8960 | F16    |
| Gemma 4 26B  | `ffn_gate_up_exps`     |       2816 |       1408 | `Q4_0` |
|              | `ffn_down_exps`        |        704 |       2816 | `Q4_0` |
|              | `ffn_gate`/`ffn_up`    |       2816 |       2112 | `Q4_0` |
|              | `ffn_down`             |       2112 |       2816 | `Q4_0` |
|              | `token_embd` (head)    |       2816 |     262144 | `Q6_K` |
| Gemma 4 31B  | `ffn_gate`/`ffn_up`    |       5376 |      21504 | `Q4_0` |
|              | `ffn_down`             |      21504 |       5376 | `Q4_0` |
|              | `token_embd` (head)    |       5376 |     262144 | `Q4_0` |
| Qwen3.6 35B  | `ffn_gate_exps`/up     |       2048 |        512 | `Q4_K` |
|              | `ffn_down_exps`        |        512 |       2048 | `Q5_K` |
| Qwen3.8 27B  | `ffn_gate`/`ffn_up`    |       5120 |      17408 | mixed  |
|              | `ffn_down`             |      17408 |       5120 | mixed  |

The Qwen3.8 27B formats vary per tensor and per block (`Q5_K`, `IQ4_XS`,
`Q4_K`, `Q6_K`, `IQ4_NL`, `Q8_0`, `Q3_K`, `IQ3_S`), so no single format covers
one projection across the stack.

## Extents and granularity

The extrema over the target set:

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
multiples of 64, but not of 128.

Every target `rows` is a multiple of 32, so every target matrix satisfies its
own format's block constraint. The rows that are not multiples of 256 are:

| rows | artifact     | tensor           |
| ---: | :----------- | :--------------- |
|  320 | ISTA Qwen3.8 | `hc_*_up`        |
|  640 | ISTA Qwen3.8 | `ffn_down_exps`  |
|  704 | Gemma 4 26B  | `ffn_down_exps`  |
| 2112 | Gemma 4 26B  | dense `ffn_down` |

All four are multiples of 64. 320, 704 and 2112 are not multiples of 128, which
is what sets the 64 row granularity; 640 is a multiple of 128. The
256-superblock formats additionally constrain `rows` to multiples of 256, which
is tighter than the dimension set's own row granularity.

## Fused matmuls

llama.cpp may fuse column-parallel matmuls that share `rows` into one wider
`cols`, for example FFN gate+up, and potentially Q/K/V. That changes `cols` and
therefore which column granularity fits, but it does not change `rows`.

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

## Provenance

Block sizes and type ids are from `ggml/src/ggml-common.h` and
`ggml/src/ggml.c` (`ggml_type_traits`), llama.cpp `b12484-11-gd26efdb`. The
per-artifact shapes and allocations are summarized in
[`docs/targets.md`](../../../docs/targets.md) and come from each GGUF tensor
table.
