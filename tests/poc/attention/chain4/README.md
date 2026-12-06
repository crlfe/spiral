> Role: record (proof of concept). Four-tile east cascade with one-chain and
> eight-chain entry points. Open work: [`TODO.md`](TODO.md).

# Four-tile chain attention

`chain4` names the cascade length, not the number of chains. Every chain is
four compute tiles in four columns, and the `(m,l,y)` state merges west to
east. Two Python entry points share the device kernels:

| entry point                  | chains | heads | tiles |
| :--------------------------- | -----: | ----: | ----: |
| `attention_one_chain.py`     |      1 |     1 |     4 |
| `attention_eight_chains.py`  |      8 |     8 |    32 |

The one-chain probe is the measurement vehicle for the merge and local work.
The eight-chain probe is the full E2B layer shape on the mmul-like tile array.

## One chain

```text
G0 keys 0-127 -> G1 keys 128-255 -> G2 keys 256-383 -> G3 keys 384-511 -> DMA
```

One query head, four key partitions, one compute tile per group (columns 0-3,
one compute row). Q is one broadcast FIFO because this is a single head. Only
the chain end writes the head output.

## Eight chains

Eight heads, one per chain, on all eight columns and all four compute rows.
Each row carries two chains, columns 0-3 and 4-7.

```text
row 5:  head 3 x4 | head 7 x4
row 4:  head 2 x4 | head 6 x4
row 3:  head 1 x4 | head 5 x4
row 2:  head 0 x4 | head 4 x4
        cols 0-3  | cols 4-7
```

Each column owns one key partition. The Shim stream is forwarded through the
column MemTile to the four compute rows, matching the flow input path, so the
four heads in that column share the same K/V stream. The chain role is a mode
word in one `chain4_step` kernel (`FROM_LEFT`, `TO_RIGHT`); the chain end calls
`chain4_write`. The first object of each column's input stream is a config
prelude; the MemTile forwards it to the four compute rows, which share the mode.
`chain4_read_mode` copies the word into a per-tile buffer. A separate config
FIFO would need a third input DMA channel, and the compute tile has only two;
the prelude is the flow's config path. The two
column sets duplicate the four partitions. Q is one group stream per column,
split to its four compute rows through the MemTile, matching the mmul weight
path. The four chain ends in column 3 and the four in column 7 write into a
MemTile output join, one 16 KiB group object per side; the host drains two
transfers instead of eight.

## Run

```sh
source tools/env.sh
python tests/poc/attention/chain4/attention_one_chain.py --keys 64
python tests/poc/attention/chain4/attention_one_chain.py --keys 512
python tests/poc/attention/chain4/attention_eight_chains.py --keys 512
python tests/poc/attention/chain4/attention_eight_chains.py \
    --keys 2048 --window 512
```

The probes default to traced. `--no-trace` runs `run_iters` with five warm-up
and twenty timed calls; `--warmup` and `--iters` change those counts and
`--seed` selects the input sample. The eight-chain probe also has
`--rounds N` to repeat the sequence inside one dispatch, `--reclaim-bds` to
run eight rounds, and `--no-compute` to skip the tile calls for a baseline.

The one-chain trace uses one event pair per worker around the whole body, with
a nested pair around the merge. The eight-chain trace covers the chain start
and end of each chain (16 tiles): the trace overlay has 32 packet IDs for the
whole device, so tracing all 32 tiles is rejected at lowering.

## Results

Scalar softmax baseline (`--scalar-exp`):

| keys | one-chain cycles | eight-chain cycles | eight-chain error | ratio |
| ---: | ---------------: | -----------------: | ----------------: | ----: |
|   64 |          177,073 |            183,720 |          0.003888 | 0.453 |
|  512 |          919,914 |            931,112 |          0.001753 | 0.637 |
| 2048 |        3,560,553 |          4,319,704 |          0.001093 | 0.799 |

One-chain errors are 0.003856, 0.001204 and 0.000773 at 64, 512 and 2048.
Cycles vary by about 1% between runs; the table is one session. The
eight-chain 2048 span includes cross-chain start/end skew; the one-chain
column is the per-chain work.

Seeds 1-5 verify at 512 keys; seed 2 also verifies at 2048 (ratio 0.670). The
2048 dense case now passes the `max(1e-3, 1e-2 * scale)` policy. The chain
build defines `ATTN_PRECISE_ACCUM`: the softmax weight is split into bf16 hi/lo
limbs before the V accumulation, and a tile whose running max does not change
skips the rescaling round trip. The older single-tile GQA and single-head
probes leave the flag off and remain above the policy on dense 2048; their
one-state accumulation lacks the chain's partition plus f32 merge.

## Window

`--window N` keeps only the last N keys and repartitions that window four
ways. At `--keys 2048 --window 512` the layer runs 512 effective keys in
4 x 128 partitions and takes 456 us on the NPU, the same as the dense 512
layer. The reference is computed from the clipped K/V.

The eight-head windowed sample passes at ratio 0.534 with `--head-dim 256`,
the E2B SWA head width. The 256-wide shape takes 396 us warm and 366 us in the
soak, against 458 us for the 512-wide window.

The scalar softmax was the real bottleneck. The vector path (the default)
evaluates the
32-lane exponentials with the bf16 exp polynomial, splitting the f32 exponent
into hi/lo limbs. It is both faster and more accurate than the scalar
`fast_exp`: the 256-wide SWA drops from 396 us warm / 366 us soaked to
145.6 us warm / 119.5 us soaked at the same ratio 0.535. The same path takes
the dense 2048 layer from 1,661 us to 645.1 us warm / 623.2 us soaked at
ratio 0.799.

## Depth

K/V L2 staging is depth 2. L1 depth 2 fits the 256-wide 16-key tile and is the
best setting: 142.6 us against 150-153 us at (1,1), (1,2) and (2,1)
`(l1, l2)`. The 512-wide 16-key tile needs 32 KiB per buffer and cannot
double-buffer; the placer rejects depth 2. A 512-wide 8-key tile fits depth 2,
but the vector softmax is a 16-key path; the scalar precise fallback is 460 us,
so that shape is not useful until an 8-key vector exponential exists.

`--kv-l1-depth` and `--kv-l2-depth` override the automatic choice.

## Independent slot caches

The production 4-slot shape gives each query row its own K/V cache. Each
column input stream is now `[config][slot 0 tiles][slot 1][slot 2][slot 3]`,
and the four heads in the column share those four caches. The tile kernel is
one row at a time (`attention_tile_row`), so the K/V data is four times larger
and the per-tile program is smaller.

| case             |     warm |     soak | ratio | thermal      |
| :--------------- | -------: | -------: | ----: | :----------- |
| full 2048, 512-d | 914.4 us | 873.6 us | 0.645 | 68.5 C, 2933 |
| SWA 512, 256-d   | 163.4 us | 128.3 us | 0.618 | 83.6 C, 3337 |
| E2B mix          |   314 us |   277 us |     — | —            |

Against the old CPU numbers (1,754/335/619 us) that is ~2.0x full, ~2.6x SWA
and ~2.2x mix. The CPU numbers are not the 4-slot shape yet; the matched CPU
run is the next gate.

## The eight chains are free

| keys |  one chain | eight chains | change |
| ---: | ---------: | -----------: | -----: |
|  512 |   458.2 us |     459.2 us |  +0.2% |
| 2048 | 1,734.2 us |   1,660.9 us |  -4.2% |

The wall-clock device time is essentially the one-chain time, and at 2048 the
eight chains are a little faster. Eight parallel chains, the vertical K/V
broadcast, the duplicated column streams and the 32-tile occupancy do not add
measurable serialization.

## Merge cost

Local attention is linear in keys: ~110k cycles per 16-key tile after the
hi/lo weight split, so ~880k at 512 keys and ~3.5M at 2048. The merge is not:
each hop is ~21k cycles, and the chain-end merge is ~65-73k including the f32
accumulator transfer and the final store. The merge is ~8% of a 512-key chain
and ~2% at 2048.

The first merge version used a scalar 16-lane loop. That throttled the sender
to ~460k cycles per hop and made the 512-key chain 2.49M cycles. Replacing the
lane loop with 16-lane `aie::load_v`/`aie::mul`/`aie::store_v` took the hop to
~21k and the chain to 0.90M. Vectorizing the final bf16 store removed a
further ~240k constant from the end tile.

Program memory, no-trace builds: the independent-slot eight-chain build peaks
at 11,632 B of 16 KiB (71.0%) with a 1,856 B stack frame; the one-chain build
is 10,816 B with a 1,344 B stack. The one-row tile kernel is smaller than the
four-row kernel.

## Timing

Wall-clock comes from `run_iters` with five warm-up calls and twenty timed
calls. The runtime returns a dispatch result, so `bench.npu` is
submit-to-completion on the host clock, less the median empty-dispatch
overhead (~50-60 us). That is a measured device time, not a clock conversion.
`e2e` is the whole Python call and is dominated by host staging (~4-6 ms).

| probe        |          keys | NPU median |    NPU min |
| :----------- | ------------: | ---------: | ---------: |
| eight chains |            64 |   116.1 us |   109.3 us |
| eight chains |           512 |   459.2 us |   452.9 us |
| eight chains |          2048 | 1,660.9 us | 1,648.9 us |
| one chain    |           512 |   458.2 us |   452.7 us |
| one chain    |          2048 | 1,734.2 us | 1,666.7 us |
| eight chains | 2048/512, 256 |   396.2 us |   390.0 us |

CPU attention is a direct measurement, not a derived mix: four slots,
`-fa off`, one fallback thread, summing `kq`, `kq_soft_max`, `kqv` and
`kqv_out` for the last decode batch on the seven full layers
(4, 9, 14, 19, 24, 29, 34), normalized to four rows. Measured 2026-12-05 with
llama.cpp `build-server` and `gemma-4-E2B_q4_0-it.gguf`: `llama-server -np 4
-fa off -lv 4` with `SPIRAL_PROFILE_CPU=1`, `SPIRAL_CPU_THREADS=1` and four
concurrent requests. The 2048 run uses a 2021-token prompt padded to 2048
keys; its last decode batch is `ne=[2048,4,8,2]`, normalized by its eight
rows. The 512 run pads to 512 keys.

Vector softmax (default, production):

| case                    | shape             | vector exp |
| :---------------------- | :---------------- | ---------: |
| 8 chains                | full 2048, 512-d  |     691 us |
| CPU                     | full 2048, 512-d  |   1,754 us |
| 8 chains                | SWA 512, 256-d    |     149 us |
| CPU                     | SWA 512, 256-d    |     335 us |
| 8 chains                | E2B mix           |     220 us |
| CPU                     | E2B mix           |     619 us |

The vector-softmax layer is ~2.8x faster than the CPU at full 2048 (626 us
soaked against 1,754 us) and ~2.4x at SWA 512/256 (139 us against 335 us).
Weighted 28/7, the E2B mix is ~236 us against 619 us, ~2.6x. The scalar
baseline was parity; the softmax was the whole difference.

The CPU numbers are upper bounds because `SPIRAL_PROFILE_CPU` runs each node
as a one-node view; they are short-run figures, not a CPU soak.

## Soak

`soak.py` runs the eight-chain probe back to back for 180 s with
`--rounds 8`, takes `run_iters` batches, and samples Tctl, iGPU, fans and NPU
clocks every 0.5 s. The host configuration check passed; fclk and socclk were
observed, not controlled. Last-60 s values:

| keys | sustained per round |  warm 5+20 |   Tctl | fans | iGPU |
| ---: | ------------------: | ---------: | -----: | ---: | ---: |
|  512 |            472.2 us |   459.2 us | 71.0 C | 2796 | 47 C |
| 2048 |          1,779.3 us | 1,660.9 us | 49.1 C |    0 | 44 C |

Sustained performance holds within 2.8% at 512 and 7.1% at 2048. The 512
stress run is the hotter one: its host batch rate is ~2.7x the 2048 run's, so
the CPU package heats even though the 2048 round does more NPU work. The 512
run reaches a fan-on plateau; the clean 2048 run stays fanless. A second 2048
soak measured 1,839.6 us, so the sustained range is 1,779-1,840 us. This is a
dense stress loop, not the production per-token layer rate.

With the soak values the gate is: 512 keys 472 us against the CPU's 627 us
(~1.33x faster) and the E2B mix ~734 us against 852 us (~1.16x, indicative).
Dense 2048 is 1,779 us against 1,754 us, so the NPU is about 1.4% slower in
the sustained soak; the warm 5+20 run is 1.06x faster. The dense 2048 margin
is therefore gone, while the 512 and mix cases remain ahead. The CPU side is
not soaked, so the ratios are provisional.

## Scope

Working:

- one head on four tiles, and eight heads on all 32 tiles;
- Q through the per-group split: one group stream per column, split to the
  four compute rows through the MemTile;
- K/V through the column MemTile forward, with the config prelude as the
  first object; L2 depth 2 and L1 depth 2 when the tile fits;
- east cascade carrying `(m,l,y)`;
- chain-end output only, joined per side at the MemTile (two host drains);
- chain-level cycles from the start and end tiles;
- the sliding-window clip and a 256-wide SWA head variant.

Not covered yet:

- per-slot KV caches;
- KV append, Q/K norm, RoPE;
- output projection;
- production reconfiguration boundary.

## Next

1. Measure and soak the CPU at the actual 4-slot shape (`1 token x 4
   sequences`); the old 1,754/335/619 us are not that shape.
2. Start the integration path: KV append, RoPE, and the attn_output link.
3. Keep the 4x K/V volume in mind for L1 and for the next tile-height change.
