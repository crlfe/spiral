> Role: record (proof of concept). The scalar kernel is a correctness and
> dataflow baseline, not a performance result.

# Decode attention probe

One query head, four rows, streamed K/V tiles. The query and online-softmax
state stay in L1; K and V arrive as `[2][8][512]` bf16 tiles, with K first and V
second. The probe computes `softmax(Q K^T / sqrt(512)) V` and checks the result
against an f32 NumPy reference over the same bf16 inputs.

Scope: decode only. RoPE, Q/K norm, KV append, GQA, masking and sliding window
are not included.

## Files

```text
attention.py              host packing, JIT program, reference and timing
attention_common.aie.h    constants, state, fast_exp, dot and output update
attention_zero.aie.cc     zero the running max/sum and f32 accumulator
attention_tile.aie.cc     one 8-key tile: QK^T, online softmax, scores*V
attention_final.aie.cc    divide by the softmax sum and store bf16
```

## Run

```sh
source tools/env.sh
python tests/poc/attention/attention.py --keys 8
python tests/poc/attention/attention.py --keys 64 --no-trace
```

`--simple` uses zero Q/K and unit V to check the softmax/accumulator plumbing.
`--no-trace` skips the per-tile trace and reports wall time; use it for contexts
where the trace-event pairing is not reliable.

## Result

One head, four rows, head dim 512, seed 1, 8 keys (one tile):

```text
cycles        3,800,464
cycles/key      475,058
max abs error     0.007766
tolerance ratio   0.799
```

Larger contexts verify but are far too slow for this scalar output update:

| keys | mode | wall | max abs error | ratio |
| ---: | :--- | ---: | ------------: | ----: |
|   64 | no trace | 338 ms | 0.003856 | 0.986 |
|  512 | no trace | 408 ms | 0.000976 | 0.744 |

The QK^T tile is vectorized, but the `scores*V` accumulator is still a scalar
loop. At ~475k cycles/key, 2048 keys is on the order of `10^9` cycles per head:
this is not competitive with the CPU attention island.

The probe therefore establishes the dataflow and the oracle, but not viability.
The next iteration must vectorize the output accumulator with the same
hi/lo-limb pattern as the mlir-aie flash-attention kernels
(`aie_kernels/linalg/flash_attn_prefill.h`, `flm_gemma4/decode_attn_kv.cc`):
exact f32 vector multiply is emulated, and a plain bf16 accumulator failed the
tolerance at 64 keys.

## Next

1. Replace the scalar `update_output` with a vectorized hi/lo accumulator and
   measure cycles/key at 512 and 2048 keys.
2. Add GQA (8 query heads sharing one KV head), then RoPE, Q/K norm and KV
   append.
3. Only after a per-head cycle win, wire the decode attention into the backend
   as one call per layer; prefill attention stays on the CPU.
