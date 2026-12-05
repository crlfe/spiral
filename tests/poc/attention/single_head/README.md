> Role: record (proof of concept). The vectorized kernel is a decode-attention
> feasibility probe, not a production policy.

# Decode attention probe

One query head, four rows, streamed K/V tiles. The query and online-softmax
state stay in L1; K and V arrive as `[2][8][512]` bf16 tiles, with K first and V
second. The probe computes `softmax(Q K^T / sqrt(512)) V` and checks the result
against an f32 NumPy reference over the same bf16 inputs.

Scope: decode only. RoPE, Q/K norm, KV append, GQA, masking and sliding window
are not included.

## Files

```text
attention.py                 host packing, JIT program, reference and timing
../common/attention_common.aie.h  constants, state, fast_exp, vector dot/update
../common/attention_zero.aie.cc   zero the running max/sum and f32 accumulator
../common/attention_tile.aie.cc   one 16-key tile: QK^T, online softmax, scores*V
../common/attention_final.aie.cc  divide by the softmax sum and store bf16
```

The f32 accumulator is 64-byte aligned in `State`. A 64-lane vector store to a
32-byte-aligned base silently corrupts the running max/sum; the padding is not
optional.

## Run

```sh
source tools/env.sh
python tests/poc/attention/single_head/attention.py --keys 8
python tests/poc/attention/single_head/attention.py --keys 64
python tests/poc/attention/single_head/attention.py --keys 512 --no-trace
```

`--simple` uses zero Q/K and unit V to check the softmax/accumulator plumbing.
`--no-trace` skips the per-tile trace and reports wall time; the trace event
pairing is unreliable above 8 tiles.

## Result

One head, four rows, head dim 512, seed 1:

| keys | tiles | mode | cycles | cycles/key | max abs error | ratio |
| --: | --: | :-- | --: | --: | --: | --: |
| 16 | 1 | trace | 94,346 | 5,897 | 0.006849 | 0.461 |
| 64 | 4 | trace | 402,032 | 6,282 | 0.004686 | 0.719 |
| 512 | 32 | no trace | — | — | 0.002390 | 0.912 |

Program memory for the 4-tile build: 8112 B of 16384 (50%), stack 1344 B.
The 16-key tile is the largest fit: K/V is 32 KB per object, plus 8 KB of state,
4 KB Q and 4 KB output.

The earlier 16-key attempt failed because `attention.py` still declared an
8-key tile while the kernel read 16. `TILE_KEYS` is now parsed from the kernel
header, so a host/kernel mismatch fails loudly instead of producing NaNs.

The tile now computes all scores first, reduces each row once per key, rescales
the f32 accumulator once per row, and adds each key's contribution with one
32-lane `mac`. The f32 accumulator uses bf16 hi/lo limbs for the rescale; the
per-key `P*V` add is a single native bf16 mac into the f32 accumulator. This is
about 75x faster than the scalar baseline (475k -> 6.3k cycles/key). Softmax
weights are bf16; the probe uses a named `max(1e-3, 1e-2 * scale)` policy, not
the production matmul tolerance.

At ~6.3k cycles/key, 2048 keys is ~13M cycles per head. With 8 heads per layer
and 35 layers, this probe does not yet establish an end-to-end win over the CPU
attention island; it establishes the dataflow, the vector accumulator and a
real per-head number to optimize against.

## Next

1. Add the 8-head GQA shape and measure aggregate cycles per layer, not one head.
   The 16-key tile is the current L1 limit; 32 keys would need 64 KB just for
   K/V.
2. Add RoPE, Q/K norm and KV append.
3. Compare the NPU per-layer cost with the CPU attention island at 512/2048
   keys before backend integration.
4. Prefill attention stays on the CPU for now.
