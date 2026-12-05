> Role: record (proof of concept). Eight query heads share one KV head.

# GQA decode attention probe

E2B-shaped decode attention: 8 query heads, 1 KV head, head dim 512, four
rows, streamed K/V, online softmax. Each head runs on its own compute tile;
K/V is one FIFO stream broadcast to all eight workers. Each worker has its own
f32 state and output. The tile kernels are shared with `../common/`.

This is still decode-only. RoPE, Q/K norm and KV append are not included.
`--window N` takes the last N keys, which is the decode sliding-window case; no
causal mask is needed for decode.

## Run

```sh
source tools/env.sh
python tests/poc/attention/gqa/attention_gqa.py --keys 16
python tests/poc/attention/gqa/attention_gqa.py --keys 512 --no-trace
python tests/poc/attention/gqa/attention_gqa.py --keys 2048 --window 512 --no-trace
```

## Result

Seed 1, one 16-key tile:

```text
heads: 8, rows: 4, keys: 16
layer cycles: 94,623
cycles/key:   5,914
max abs error: 0.0091
tolerance ratio: 0.505
program memory: 7968 B / 16384 B
stack: 1344 B
```

Compare with the single-head probe at the same tile: 94,346 layer cycles. Eight
heads on eight tiles cost essentially one head's wall time; K/V is shared and
the heads run in parallel. That is the expected GQA property, and the first
number that can be compared with the CPU attention island per layer.

A 512-key run verifies at `max abs error 0.0027`, `ratio 0.989`, wall 318 ms.
Per-tile tracing is reliable for one tile; above that the trace event pairing
currently fails, so larger contexts report correctness and wall only.

The 2048-key runs are numerically borderline: both the dense run and
`--window 512` reach `ratio 1.114` against the probe's `max(1e-3, 1e-2 * scale)`
policy (max abs error 0.0015 dense, 0.0033 windowed). The bf16 softmax weights
are the likely source. Do not treat these as production-exact.

## CPU comparison

llama.cpp CPU attention, `-fa off`, one fallback thread, four rows, 8 Q heads
and one KV head. The CPU numbers are the sum of the `kq-*`, `kq_soft_max-*`,
`kqv-*` and `kqv_out-*` nodes for the last decode step; `SPIRAL_PROFILE_CPU`
runs each node as a one-node view, so these are upper bounds.

| context | CPU per layer |    NPU cycles | note                            |
| ------: | ------------: | ------------: | :------------------------------ |
|      16 |        186 us |        94,623 | one 16-key tile                 |
|     512 |        661 us |     3,027,936 | 32 tiles                        |
|    2048 |        888 us |    ~4,845,000 | 28 SWA at 512, 7 full at 2048   |

The CPU numbers are wall-clock node sums. The NPU column is cycles only.
Under the repository time rule (`AGENTS.md`) those cycles are not converted to
time; the earlier 1.4 GHz table and a later 2.11 GHz attempt are withdrawn. A
wall-clock NPU kernel measurement is still needed, so this probe cannot place
a crossover yet.

E2B has 28 sliding-window layers capped at 512 and 7 full layers. Weighting
the per-tile cycle count gives ~4.85M cycles/layer at 2048. Dense 2048 is
12.11M cycles; the window cuts the KV tiles from 128 to 32.

The CPU numbers include per-node dispatch; the 512-key attention matmuls are
633 us of the 661 us, so the conclusion is not a dispatch artifact.

## Next

- Tighten the softmax-weight precision if the 2048 policy must pass; bf16
  weights are currently 11% over the probe tolerance.
- Optimize the NPU tile enough to move the crossover beyond 512 keys; the
  current 32-lane mac path is not competitive there.
- Add KV append and RoPE only after the attention-only comparison is understood.
