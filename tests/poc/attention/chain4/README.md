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

Each column owns one key partition and broadcasts it down the four compute
rows, so the four heads in that column share the same K/V stream. The two
column sets duplicate the four partitions. Q is one stream per head. The chain
ends in columns 3 and 7 write the head outputs.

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

One chain, four tiles:

| keys | chain cycles | cycles/key | end-tile merge |
| ---: | -----------: | ---------: | -------------: |
|   64 |      173,969 |      2,718 |         72,196 |
|  512 |      900,859 |      1,759 |         72,783 |
| 2048 |    3,360,468 |      1,641 |         65,159 |

Eight chains, 32 tiles:

| keys | layer cycles | cycles/key | max abs error | tolerance ratio |
| ---: | -----------: | ---------: | ------------: | --------------: |
|   64 |      180,456 |      2,820 |      0.004741 |           0.553 |
|  512 |      908,801 |      1,775 |      0.002684 |           0.975 |
| 2048 |    3,383,577 |      1,652 |      0.001525 |           1.114 |

One-chain correctness:

| keys | max abs error | tolerance ratio |
| ---: | ------------: | --------------: |
|   64 |      0.005188 |           0.796 |
|  512 |      0.002390 |           0.912 |
| 2048 |      0.001109 |           1.109 |

Layer cycles are the span from the earliest chain start to the latest chain
end. Cycle counts vary by about 1% between runs; the tables are one session,
so compare values within a boot. Seeds 1-3 verify the one-chain probe at 64 and
512 keys; seeds 1-5 verify the eight-chain probe at 512 keys with ratios
0.59-0.98. The 2048 runs fail the `max(1e-3, 1e-2 * scale)` probe policy at
1.109 and 1.114, the same bf16 softmax-weight boundary as the GQA probe. Do not
widen the tolerance to hide it.

## Window

`--window N` keeps only the last N keys and repartitions that window four
ways. At `--keys 2048 --window 512` the layer runs 512 effective keys in
4 x 128 partitions and takes 448 us on the NPU, the same as the dense 512
layer. The reference is computed from the clipped K/V.

The eight-head windowed sample still hits the 2048 numeric boundary
(ratio 1.114); the one-head probe passes at 0.620. That is the known bf16
softmax-weight limit, not the clip. E2B's SWA layers also use 256-wide heads,
so a faithful mix still needs a 256-dim variant.

## The eight chains are free

| keys | one chain | eight chains | change |
| ---: | --------: | -----------: | -----: |
|   64 |   173,969 |      180,456 |  +3.7% |
|  512 |   900,859 |      908,801 |  +0.9% |
| 2048 | 3,360,468 |    3,383,577 |  +0.7% |

The layer cycle count is essentially the one-chain count. Eight parallel
chains, the
vertical K/V broadcast, the duplicated column streams and the 32-tile
occupancy do not add measurable serialization at these sizes.

## Merge cost

Local attention is linear in keys: ~103k cycles per 16-key tile, so ~827k at
512 keys and ~3.28M at 2048. The merge is not: each hop is ~21k cycles, and
the chain-end merge is ~65-73k including the f32 accumulator transfer and the
final store. The merge is 8% of a 512-key chain and 2% at 2048.

The first merge version used a scalar 16-lane loop. That throttled the sender
to ~460k cycles per hop and made the 512-key chain 2.49M cycles. Replacing the
lane loop with 16-lane `aie::load_v`/`aie::mul`/`aie::store_v` took the hop to
~21k and the chain to 0.90M. Vectorizing the final bf16 store removed a
further ~240k constant from the end tile.

Program memory:

| probe        | peak `.text` |   stack |
| :----------- | -----------: | ------: |
| one chain    |     10,576 B | 1,344 B |
| eight chains |     11,728 B | 1,344 B |

The eight-chain peak is 71.6% of 16 KiB, on the chain-end cores in columns 3
and 7.

## Timing

Cycles are the kernel comparison. Wall-clock comes from the same helper the
other probes use: `run_iters` with five warm-up calls and twenty timed calls.
The runtime returns a dispatch result, so `bench.npu` is submit-to-completion
on the host clock, less the median empty-dispatch overhead (~50-60 us). That
is a measured device time, not a clock conversion. `e2e` is the whole Python
call and is dominated by host staging.

| probe        | keys | NPU median |    NPU min | e2e median |
| :----------- | ---: | ---------: | ---------: | ---------: |
| one chain    |   64 |   100.4 us |    87.5 us |    4.87 ms |
| eight chains |   64 |   110.5 us |    96.1 us |    4.05 ms |
| one chain    |  512 |   445.5 us |   436.5 us |    6.36 ms |
| eight chains |  512 |   450.6 us |   435.7 us |    4.39 ms |
| one chain    | 2048 | 1,668.0 us | 1,634.7 us |    5.88 ms |
| eight chains | 2048 | 1,627.3 us | 1,617.1 us |    5.60 ms |

The one-chain and eight-chain NPU times agree within 3%, so the eight chains
really do run in parallel. The e2e column is the per-call host cost that the
old whole-call wall was mostly measuring; it is not the attention kernel.

CPU attention is a direct measurement, not a derived mix: four slots,
`-fa off`, one fallback thread, summing `kq`, `kq_soft_max`, `kqv` and
`kqv_out` for the last decode batch on the seven full layers
(4, 9, 14, 19, 24, 29, 34), normalized to four rows. Measured 2026-12-05 with
llama.cpp `build-server` and `gemma-4-E2B_q4_0-it.gguf`: `llama-server -np 4
-fa off -lv 4` with `SPIRAL_PROFILE_CPU=1`, `SPIRAL_CPU_THREADS=1` and four
concurrent requests. The 2048 run uses a 2021-token prompt padded to 2048
keys; its last decode batch is `ne=[2048,4,8,2]`, normalized by its eight
rows. The 512 run pads to 512 keys. The 512 figure is close to the earlier
661 us record.

| case       | keys |     time |
| :--------- | :--- | -------: |
| 8 chains   | 512  |   451 us |
| CPU        | 512  |   627 us |
| 8 chains   | 2048 | 1,627 us |
| CPU        | 2048 | 1,754 us |

The warm eight-chain layer is ~1.39x faster than the CPU at the 512 window
and ~1.08x faster on a dense 2048 layer; the soak below shrinks the dense
margin to ~1.05x. The E2B mix is ~686 us against the CPU's
852 us (~1.24x), but it is indicative: E2B's SWA layers use 256-wide heads
while this CPU run and the probe use 512. The 512 and dense 2048 rows are
like-for-like.

The CPU numbers are upper bounds because `SPIRAL_PROFILE_CPU` runs each node
as a one-node view; they are short-run figures, not a CPU soak.

## Soak

`soak.py` runs the eight-chain probe back to back for 180 s with
`--rounds 8`, takes `run_iters` batches, and samples Tctl, iGPU, fans and NPU
clocks every 0.5 s. The host configuration check passed; fclk and socclk were
observed, not controlled. Last-60 s values:

| keys | sustained per round |  warm 5+20 |   Tctl | fans | iGPU |
| ---: | ------------------: | ---------: | -----: | ---: | ---: |
|  512 |            452.2 us |   450.6 us | 67.2 C | 2607 | 44 C |
| 2048 |          1,670.3 us | 1,627.3 us | 47.6 C |    0 | 43 C |

Sustained performance holds within 0.4% at 512 and 2.6% at 2048. The 512 stress
run is the hotter one: its host batch rate is ~2.7x the 2048 run's, so the CPU
package heats even though the 2048 round does more NPU work. The 512 run
reaches a fan-on plateau; the clean 2048 run stays fanless. This is a dense
stress loop, not the production per-token layer rate.

With the soak values the gate is: 512 keys 452 us against the CPU's 627 us
(~1.39x faster), 2048 keys 1,670 us against 1,754 us (~1.05x faster). The E2B
mix is ~696 us against 852 us (~1.22x, indicative). The dense 2048 margin is
thin but positive. The CPU side is not soaked, so treat the ratio as
provisional pending a matched CPU run.

## Scaling

`--rounds N` repeats the fill/run/drain sequence inside one dispatch, so the
per-call setup is paid once. `--reclaim-bds` lets it run eight rounds without
exhausting the 16 buffer descriptors. This is a cross-check on the `run_iters`
numbers:

| keys | marginal per round (min) | marginal per round (late) |
| ---: | -----------------------: | ------------------------: |
|  512 |                   454 us |                   1086 us |
| 2048 |                 1,619 us |                  2,083 us |

The min-based marginal matches the `run_iters` NPU median (451 and 1,627 us),
so the warm device time is consistent across two independent methods. The late
marginal is an e2e number and includes host staging plus the power-limited
state; it is not the device time and not a serialization bug.
The no-compute wall delta was also tried, but the async fills overlap
differently without the tile calls, so that baseline is not quoted.

## Scope

Working:

- one head on four tiles, and eight heads on all 32 tiles;
- one Q stream per head;
- one K/V column stream per partition, broadcast down four rows in the
  eight-chain probe;
- east cascade carrying `(m,l,y)`;
- chain-end output only;
- chain-level cycles from the start and end tiles.

Not covered yet:

- Q through the per-group split weight stream (Q is still a broadcast FIFO);
- sliding-window key clipping;
- per-slot KV caches;
- KV append, Q/K norm, RoPE;
- output projection;
- production reconfiguration boundary.

## Next

The wall-clock comparison now passes provisionally. The remaining work is in
[`TODO.md`](TODO.md):

1. resolve the 2048 numeric boundary before claiming an exact full layer;
2. move Q to the per-group split weight stream;
3. measure the E2B mix on the device with the new window clip;
4. repeat the CPU comparison in a matched soak.
